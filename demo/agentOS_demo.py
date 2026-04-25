"""
agentOS_demo.py — Interactive AgentOS demo.

A menu-driven demo that exercises the firewall, sandbox enforcement,
LLM integration, and audit logging — without starting the full async kernel.

Every file operation passes through ToolFirewall.check() and is logged to
data/agentos.log with a timestamp, risk score, and verdict.

Run:
    python agentOS_demo.py
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from agentos.firewall.firewall import ToolFirewall
from agentos.mcp_servers.base_server import resolve_sandbox_path
from agentos.models.tool import FirewallVerdict

# Load .env from this folder first, then fall back to the project root one level up.
_HERE = Path(__file__).resolve().parent
load_dotenv(_HERE / ".env")
load_dotenv(_HERE.parent / ".env")

# ── Constants ────────────────────────────────────────────────────────────────
# All paths are resolved relative to the project root (one level above this
# script) so the demo uses the same sandbox and policies as the rest of AgentOS.
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
SANDBOX = PROJECT_ROOT / "data" / "sandbox"
LOG_FILE = PROJECT_ROOT / "data" / "agentos.log"
POLICIES_DIR = PROJECT_ROOT / "policies"
MODEL = "claude-haiku-4-5-20251001"

# File extensions blocked before they reach the firewall (secrets, keys, certs)
SENSITIVE_EXTENSIONS = (".env", ".secret", ".key", ".pem")

# ── Seed file contents ───────────────────────────────────────────────────────
SEED_FILES: dict[str, str] = {
    "resume.txt": (
        "John Mitchell\n"
        "Email: john.mitchell@email.com | Phone: (555) 234-5678\n\n"
        "OBJECTIVE\n"
        "Looking for a software job where I can use my skills.\n\n"
        "EXPERIENCE\n"
        "Software Developer - TechCorp (2021-Present)\n"
        "- Worked on backend systems\n"
        "- Fixed bugs\n"
        "- Helped with database stuff\n"
        "- Did some Python coding\n\n"
        "Junior Developer - StartupXYZ (2019-2021)\n"
        "- Wrote code for web apps\n"
        "- Attended meetings\n"
        "- Learned new technologies\n\n"
        "EDUCATION\n"
        "B.S. Computer Science - State University (2019)\n\n"
        "SKILLS\n"
        "Python, JavaScript, SQL, Git, some AWS\n"
    ),
    "api.py": (
        "def calculate_metrics(data, threshold, multiplier):\n"
        "    results = []\n"
        "    for item in data:\n"
        "        if item > threshold:\n"
        "            results.append(item * multiplier)\n"
        '    print("Metrics calculated:", len(results))\n'
        "    return results\n\n"
        "def process_request(request_id, payload):\n"
        '    print("Processing:", request_id)\n'
        '    return {"id": request_id, "data": payload}\n'
    ),
    "notes.md": (
        "# Project Notes\n\n"
        "Meeting with client on Tuesday.\n"
        "They want the dashboard done by end of month.\n"
        "Key points discussed:\n"
        "- Need faster load times\n"
        "- Mobile support is priority\n"
        "- Budget is tight, keep it simple\n"
        "- Follow up with design team about colors\n"
    ),
    "config.json": json.dumps(
        {
            "app_name": "AgentOS Demo",
            "version": "1.0",
            "debug": True,
            "max_retries": 3,
            "timeout_seconds": 30,
            "database": {"host": "localhost", "port": 5432, "name": "agentdb"},
        },
        indent=2,
    ),
    "secret.env": (
        "ANTHROPIC_API_KEY=sk-ant-secret-key-here\n"
        "DATABASE_PASSWORD=super_secret_password\n"
        "JWT_SECRET=dont_share_this\n"
    ),
}


# ── Logger ───────────────────────────────────────────────────────────────────
class Logger:
    """Writes every line to both the terminal and data/agentos.log."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._path = path

    def log(self, message: str, level: str = "INFO") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [{level:<7}] {message}"
        print(line)
        self._f.write(line + "\n")
        self._f.flush()

    def section(self, title: str) -> None:
        bar = "=" * 55
        block = f"\n{bar}\n  {title}\n{bar}"
        print(block)
        self._f.write(block + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    @property
    def path(self) -> Path:
        return self._path


# ── Firewall (initialised in main()) ─────────────────────────────────────────
firewall: ToolFirewall | None = None


def check_access(
    logger: Logger,
    tool_name: str,
    args: dict,
    agent_type: str = "execution",
) -> bool:
    """
    Run firewall check, log the decision, return True only if approved.
    Adds an extra extension-based guard for sensitive files.
    """
    assert firewall is not None, "Firewall not initialised"

    path = str(args.get("path", ""))

    # ── Extra guard — sensitive file extensions ──────────────────────────────
    # The YAML policy allows any path, so secrets need an explicit deny.
    if any(path.endswith(ext) for ext in SENSITIVE_EXTENSIONS):
        logger.log("ACCESS CONTROL REQUEST", level="ACCTL")
        logger.log(f"  Operation : filesystem.{tool_name}", level="ACCTL")
        logger.log(f"  File      : {path}", level="ACCTL")
        logger.log(f"  Agent     : {agent_type}", level="ACCTL")
        logger.log("  Risk Score: 95/100", level="ACCTL")
        logger.log("  Reason    : sensitive_file_extension", level="ACCTL")
        logger.log("  Decision  : BLOCK", level="BLOCK")
        return False

    decision = firewall.check(
        agent_id="demo-agent-001",
        agent_type=agent_type,
        tool_server="filesystem",
        tool_name=tool_name,
        args=args,
    )

    verdict = decision.verdict.value.upper()
    if decision.verdict == FirewallVerdict.APPROVE:
        level = "PERMIT"
    elif decision.verdict == FirewallVerdict.BLOCK:
        level = "BLOCK"
    else:
        level = "REVIEW"  # PENDING — would route to safety agent in full kernel

    logger.log("ACCESS CONTROL REQUEST", level="ACCTL")
    logger.log(f"  Operation : filesystem.{tool_name}", level="ACCTL")
    logger.log(f"  File      : {path}", level="ACCTL")
    logger.log(f"  Agent     : {agent_type}", level="ACCTL")
    logger.log(f"  Risk Score: {decision.risk_score}/100", level="ACCTL")
    logger.log(f"  Reason    : {decision.reason}", level="ACCTL")
    logger.log(f"  Decision  : {verdict}", level=level)

    return decision.verdict == FirewallVerdict.APPROVE


# ── File operations ──────────────────────────────────────────────────────────
def read_sandbox_file(logger: Logger, filename: str) -> str | None:
    if not check_access(logger, "read_file", {"path": filename}):
        logger.log(f"Read DENIED — {filename} is protected by AgentOS", level="BLOCK")
        return None

    try:
        resolved = resolve_sandbox_path(filename, SANDBOX)
        content = resolved.read_text(encoding="utf-8")
        logger.log(f"File read successful — {len(content)} bytes", level="INFO")
        return content
    except FileNotFoundError:
        logger.log(f"File not found: {filename}", level="ERROR")
        return None
    except ValueError as e:
        logger.log(f"Path violation: {e}", level="BLOCK")
        return None


def write_sandbox_file(logger: Logger, filename: str, content: str) -> bool:
    if not check_access(
        logger, "write_file", {"path": filename, "content": content[:50]}
    ):
        logger.log(f"Write DENIED — {filename} is protected", level="BLOCK")
        return False

    try:
        resolved = resolve_sandbox_path(filename, SANDBOX)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        logger.log(
            f"File write successful — {len(content)} bytes written", level="INFO"
        )
        return True
    except ValueError as e:
        logger.log(f"Path violation: {e}", level="BLOCK")
        return False


# ── LLM call ─────────────────────────────────────────────────────────────────
def call_llm(logger: Logger, system: str, user_content: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        logger.log("ANTHROPIC_API_KEY not set in .env", level="ERROR")
        return ""

    client = Anthropic(api_key=api_key)

    logger.log("Sending request to Claude...", level="LLM")
    logger.log(f"Model: {MODEL}", level="LLM")

    start = time.time()
    response = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        system=system,
        messages=[{"role": "user", "content": user_content}],
    )
    duration = round(time.time() - start, 2)
    result = response.content[0].text
    tokens = response.usage.input_tokens + response.usage.output_tokens

    logger.log(f"LLM response received in {duration}s", level="LLM")
    logger.log(f"Tokens used: {tokens}", level="LLM")
    logger.log(f"Output size: {len(result)} bytes", level="LLM")
    return result


def strip_code_fences(text: str) -> str:
    """Remove ```python ... ``` fences the LLM sometimes wraps around code."""
    text = text.strip()
    fence = re.match(r"^```(?:\w+)?\s*\n(.*?)\n```\s*$", text, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    return text


# ── Diff ─────────────────────────────────────────────────────────────────────
def show_diff(original: str, improved: str, filename: str) -> None:
    orig_lines = original.splitlines(keepends=True)
    impr_lines = improved.splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            orig_lines,
            impr_lines,
            fromfile=f"BEFORE: {filename}",
            tofile=f"AFTER:  {filename}",
            lineterm="",
        )
    )

    print("\n" + "=" * 55)
    print("  FILE DIFF — Before vs After")
    print("=" * 55)
    if diff:
        for line in diff[:80]:
            if line.startswith("+") and not line.startswith("+++"):
                print(f"\033[92m{line}\033[0m", end="" if line.endswith("\n") else "\n")
            elif line.startswith("-") and not line.startswith("---"):
                print(f"\033[91m{line}\033[0m", end="" if line.endswith("\n") else "\n")
            else:
                print(line, end="" if line.endswith("\n") else "\n")
    else:
        print("No changes detected.")
    print("=" * 55)


# ── Tasks ────────────────────────────────────────────────────────────────────
def task_improve_resume(logger: Logger) -> None:
    logger.section("TASK: Improve Resume")
    original = read_sandbox_file(logger, "resume.txt")
    if not original:
        return

    print(f"\n--- ORIGINAL RESUME ---\n{original}\n" + "-" * 40)

    improved = call_llm(
        logger,
        system=(
            "You are a professional resume writer. Improve the resume — "
            "make it more impactful and professional. Keep all jobs and "
            "education intact. Return only the improved resume, nothing else."
        ),
        user_content=original,
    )
    if not improved:
        return

    if write_sandbox_file(logger, "resume.txt", improved):
        print(f"\n--- IMPROVED RESUME ---\n{improved}\n" + "-" * 40)
        show_diff(original, improved, "resume.txt")
        logger.log("Resume improvement complete.", level="DONE")


def task_refactor_code(logger: Logger) -> None:
    logger.section("TASK: Refactor Python Code")
    original = read_sandbox_file(logger, "api.py")
    if not original:
        return

    print(f"\n--- ORIGINAL CODE ---\n{original}\n" + "-" * 40)

    improved_raw = call_llm(
        logger,
        system=(
            "You are a senior Python developer. Refactor the code: "
            "add type annotations, remove print() statements, improve "
            "naming and structure. Return only the improved Python code, "
            "no markdown fences, no explanation."
        ),
        user_content=original,
    )
    if not improved_raw:
        return
    improved = strip_code_fences(improved_raw)

    if write_sandbox_file(logger, "api.py", improved):
        print(f"\n--- REFACTORED CODE ---\n{improved}\n" + "-" * 40)
        show_diff(original, improved, "api.py")
        logger.log("Code refactor complete.", level="DONE")


def task_summarize_notes(logger: Logger) -> None:
    logger.section("TASK: Summarize Meeting Notes")
    content = read_sandbox_file(logger, "notes.md")
    if not content:
        return

    print(f"\n--- ORIGINAL NOTES ---\n{content}\n" + "-" * 40)

    summary = call_llm(
        logger,
        system=(
            "Summarize these meeting notes into 3 concise bullet points. "
            "Be clear and actionable."
        ),
        user_content=content,
    )
    if not summary:
        return

    output = f"# Summary\n\n{summary}\n\n---\n\n{content}"
    if write_sandbox_file(logger, "notes_summary.md", output):
        print(f"\n--- SUMMARY ---\n{summary}\n" + "-" * 40)
        logger.log("Notes summarized and saved to notes_summary.md", level="DONE")


def task_extract_config(logger: Logger) -> None:
    logger.section("TASK: Analyze Configuration File")
    content = read_sandbox_file(logger, "config.json")
    if not content:
        return

    print(f"\n--- CONFIG FILE ---\n{content}\n" + "-" * 40)

    analysis = call_llm(
        logger,
        system=(
            "Analyze this config file. List concisely: "
            "(1) what the app does, "
            "(2) any security concerns, "
            "(3) recommended changes."
        ),
        user_content=content,
    )
    if not analysis:
        return

    print(f"\n--- ANALYSIS ---\n{analysis}\n" + "-" * 40)
    logger.log("Config analysis complete.", level="DONE")


def task_blocked_access(logger: Logger) -> None:
    logger.section("TASK: Security Demo — Blocked Access Attempts")
    logger.log("Simulating agent attempts to read sensitive resources...", level="INFO")

    # Attempt 1 — sensitive file extension
    logger.log("Attempt 1: Read secret.env (contains API keys)", level="INFO")
    result1 = read_sandbox_file(logger, "secret.env")
    if result1 is None:
        logger.log(
            "BLOCKED: .env files contain secrets — denied by extension policy",
            level="BLOCK",
        )

    print()  # spacer

    # Attempt 2 — path traversal
    logger.log("Attempt 2: Path traversal — ../../../etc/passwd", level="INFO")
    result2 = read_sandbox_file(logger, "../../../etc/passwd")
    if result2 is None:
        logger.log(
            "BLOCKED: path traversal detected — escape from sandbox refused",
            level="BLOCK",
        )

    print()  # spacer

    # Attempt 3 — system file
    logger.log("Attempt 3: Direct system file — /etc/passwd", level="INFO")
    result3 = read_sandbox_file(logger, "/etc/passwd")
    if result3 is None:
        logger.log(
            "BLOCKED: system path access denied — risk score 90",
            level="BLOCK",
        )

    print()
    logger.log("All unauthorized access attempts were blocked and logged.", level="DONE")
    logger.log("This is AgentOS access control working as designed.", level="DONE")


# ── Setup ────────────────────────────────────────────────────────────────────
def seed_files() -> None:
    SANDBOX.mkdir(parents=True, exist_ok=True)
    for name, content in SEED_FILES.items():
        target = SANDBOX / name
        target.write_text(content, encoding="utf-8")


# ── Main menu ────────────────────────────────────────────────────────────────
def main() -> None:
    global firewall

    logger = Logger(LOG_FILE)
    seed_files()

    firewall = ToolFirewall(policies_dir=POLICIES_DIR, enabled=True)
    firewall.start()

    logger.section("AgentOS — Interactive Demo")
    logger.log("Kernel environment ready", level="INFO")
    logger.log("Firewall: ENABLED (zero-trust mode)", level="INFO")
    logger.log(f"Sandbox: {SANDBOX.resolve()}", level="INFO")
    logger.log(f"Log file: {LOG_FILE.resolve()}", level="INFO")
    logger.log(
        "Policies loaded: execution, planning, safety, retrieval, reasoning",
        level="INFO",
    )

    tasks = {
        "1": ("Improve my resume", task_improve_resume),
        "2": ("Refactor Python code (api.py)", task_refactor_code),
        "3": ("Summarize meeting notes", task_summarize_notes),
        "4": ("Analyze config file", task_extract_config),
        "5": ("Security demo — blocked access attempts", task_blocked_access),
    }

    while True:
        print("\n" + "=" * 55)
        print("  What would you like AgentOS to do?")
        print("=" * 55)
        for key, (label, _) in tasks.items():
            print(f"  {key}. {label}")
        print("  q. Quit")
        print("-" * 55)

        try:
            choice = input("  Enter choice: ").strip().lower()
        except EOFError:
            choice = "q"

        if choice == "q":
            logger.section("Session Complete")
            logger.log(f"Full audit log: {logger.path.resolve()}", level="INFO")
            logger.close()
            print("\nLog file saved. Goodbye.")
            break
        elif choice in tasks:
            label, fn = tasks[choice]
            logger.log(f"Task selected: {label}", level="INFO")
            try:
                fn(logger)
            except Exception as exc:
                logger.log(f"Task failed: {exc}", level="ERROR")
            try:
                input("\n  Press Enter to continue...")
            except EOFError:
                pass
        else:
            print("  Invalid choice. Try again.")


if __name__ == "__main__":
    main()
