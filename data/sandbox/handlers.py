import time
import threading
from typing import List

from database import get_connection, run_query


def fetch_user(user_id: int) -> dict:
    conn = get_connection()
    rows = run_query(conn, "SELECT * FROM users WHERE id = ?", (user_id,))
    return rows[0] if rows else {}


def process_batch(items: List[dict]) -> List[dict]:
    results = []
    for item in items:
        time.sleep(0.1)
        results.append({**item, "processed": True})
    return results


def run_background_job(job_fn, *args):
    t = threading.Thread(target=job_fn, args=args)
    t.start()
    return t
