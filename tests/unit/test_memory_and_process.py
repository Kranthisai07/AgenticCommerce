"""tests/unit/test_memory_l1.py — L1 buffer tests."""

import time
import pytest
from agentos.memory.l1_buffer import L1Buffer


def test_write_and_read(l1_buffer):
    l1_buffer.write("key1", "value1")
    entry = l1_buffer.read("key1")
    assert entry is not None
    assert entry.value == "value1"


def test_lru_eviction():
    buf = L1Buffer(max_entries=3)
    buf.write("a", 1)
    buf.write("b", 2)
    buf.write("c", 3)
    buf.write("d", 4)  # should evict "a"
    assert buf.read("a") is None
    assert buf.read("b") is not None
    assert buf.eviction_count == 1


def test_lru_order_maintained():
    buf = L1Buffer(max_entries=3)
    buf.write("a", 1)
    buf.write("b", 2)
    buf.write("c", 3)
    buf.read("a")      # access "a" — moves to MRU
    buf.write("d", 4)  # should evict "b" (now LRU)
    assert buf.read("b") is None
    assert buf.read("a") is not None


def test_ttl_expiry():
    buf = L1Buffer(default_ttl_s=1)
    buf.write("key", "val", ttl_seconds=1)
    assert buf.read("key") is not None
    # Manually expire by faking the write time
    buf._store["key"].written_at = time.time() - 2
    assert buf.read("key") is None


def test_read_all_returns_non_expired():
    buf = L1Buffer()
    buf.write("k1", "v1")
    buf.write("k2", "v2", ttl_seconds=1)
    buf._store["k2"].written_at = time.time() - 2  # expire k2
    result = buf.read_all()
    assert "k1" in result
    assert "k2" not in result


def test_clear_returns_entries():
    buf = L1Buffer()
    buf.write("a", 1)
    buf.write("b", 2)
    entries = buf.clear()
    assert len(entries) == 2
    assert buf.size == 0


"""tests/unit/test_process_table.py — Process table tests."""
from agentos.kernel.process_table import ProcessTable
from agentos.models.agent import AgentStatus, AgentType


def test_create_and_get():
    pt = ProcessTable()
    record = pt.create(AgentType.PLANNING, task_id="t1")
    assert pt.get(record.agent_id) is record
    assert record.status == AgentStatus.IDLE


def test_duplicate_agent_id_raises():
    pt = ProcessTable()
    pt.create(AgentType.PLANNING, task_id="t1", agent_id="fixed-id")
    with pytest.raises(ValueError):
        pt.create(AgentType.RETRIEVAL, task_id="t1", agent_id="fixed-id")


def test_get_by_task():
    pt = ProcessTable()
    pt.create(AgentType.PLANNING, task_id="t1")
    pt.create(AgentType.RETRIEVAL, task_id="t1")
    pt.create(AgentType.PLANNING, task_id="t2")
    t1_agents = pt.get_by_task("t1")
    assert len(t1_agents) == 2


def test_priority_ordering():
    pt = ProcessTable()
    pt.create(AgentType.EXECUTION, task_id="t1")
    pt.create(AgentType.SAFETY, task_id="t1")
    pt.create(AgentType.PLANNING, task_id="t1")
    runnable = pt.get_runnable()
    assert runnable[0].agent_type == AgentType.SAFETY  # priority 0
    assert runnable[1].agent_type == AgentType.PLANNING  # priority 1


def test_terminate():
    pt = ProcessTable()
    record = pt.create(AgentType.PLANNING, task_id="t1")
    pt.terminate(record.agent_id)
    assert pt.get(record.agent_id).status == AgentStatus.TERMINATED
    assert pt.get(record.agent_id).ended_at is not None
