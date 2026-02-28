"""
kernel/message_bus.py — Async inter-agent message bus.

Agents communicate exclusively through this bus.
The kernel is the broker — it routes messages between agent inboxes.

Why not direct queue references?
- The kernel stays in control of all communication
- Messages can be intercepted, logged, and rate-limited centrally
- Easier to debug: all messages flow through one place
"""

from __future__ import annotations

import asyncio
import time

import structlog

from agentos.models.message import Message, MessageType

logger = structlog.get_logger(__name__)


class MessageBus:
    """
    Central message broker. Routes messages between agent inboxes.
    All routing goes through route() — never put directly to agent queues.
    """

    def __init__(self, message_timeout_s: int = 30) -> None:
        self._timeout = message_timeout_s
        self._inboxes: dict[str, asyncio.Queue[Message]] = {}
        self._sent_count = 0
        self._dropped_count = 0

    def register(self, agent_id: str) -> asyncio.Queue[Message]:
        """Create and register a message queue for an agent."""
        if agent_id in self._inboxes:
            return self._inboxes[agent_id]
        q: asyncio.Queue[Message] = asyncio.Queue(maxsize=100)
        self._inboxes[agent_id] = q
        return q

    def deregister(self, agent_id: str) -> None:
        self._inboxes.pop(agent_id, None)

    async def route(self, msg: Message) -> bool:
        """
        Route a message to the destination agent's inbox.
        Returns True if delivered, False if destination not found or queue full.
        """
        if msg.is_expired():
            logger.warning("message_expired_before_delivery", msg_id=msg.msg_id,
                           from_agent=msg.from_agent, to_agent=msg.to_agent)
            self._dropped_count += 1
            return False

        inbox = self._inboxes.get(msg.to_agent)
        if inbox is None:
            logger.warning("message_no_destination", to_agent=msg.to_agent, msg_type=msg.msg_type)
            self._dropped_count += 1
            return False

        try:
            inbox.put_nowait(msg)
            self._sent_count += 1
            logger.debug("message_routed", from_agent=msg.from_agent,
                         to_agent=msg.to_agent, msg_type=msg.msg_type.value)
            return True
        except asyncio.QueueFull:
            logger.warning("message_queue_full", to_agent=msg.to_agent)
            self._dropped_count += 1
            return False

    async def receive(self, agent_id: str, timeout_s: float | None = None) -> Message | None:
        """
        Wait for the next message for agent_id.
        Returns None on timeout (not an error — agent should continue its work).
        """
        inbox = self._inboxes.get(agent_id)
        if inbox is None:
            return None
        try:
            t = timeout_s if timeout_s is not None else self._timeout
            msg = await asyncio.wait_for(inbox.get(), timeout=t)
            # Drop expired messages silently and try again
            if msg.is_expired():
                logger.debug("message_expired_on_receive", msg_id=msg.msg_id)
                return None
            return msg
        except asyncio.TimeoutError:
            return None

    async def broadcast(self, msg_template: Message, agent_ids: list[str]) -> int:
        """Send a copy of a message to multiple agents. Returns delivery count."""
        delivered = 0
        for agent_id in agent_ids:
            copy = Message(
                msg_type=msg_template.msg_type,
                from_agent=msg_template.from_agent,
                to_agent=agent_id,
                task_id=msg_template.task_id,
                payload=msg_template.payload,
                reply_to=msg_template.reply_to,
            )
            if await self.route(copy):
                delivered += 1
        return delivered

    @property
    def stats(self) -> dict:
        return {
            "registered_agents": len(self._inboxes),
            "messages_sent": self._sent_count,
            "messages_dropped": self._dropped_count,
        }
