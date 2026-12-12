import queue
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from lightllm.server.metrics import manager


@pytest.fixture
def client():
    with patch.object(manager.rpyc, "connect"), patch.object(manager.rpyc, "async_"), patch.object(
        manager.MetricClient, "start"
    ):
        client = manager.MetricClient(port=0)
    client.task_queue = queue.Queue(maxsize=1)
    return client


def test_queue_full_reports_drops_on_next_warning(client, monkeypatch):
    now = 0.0
    monkeypatch.setattr(manager.time, "monotonic", lambda: now)
    with patch.object(manager.logger, "warning") as warn:
        client.counter_inc("queued")
        warn.assert_not_called()
        client.counter_inc("dropped")
        warn.assert_called_once_with("monitor task queue is full (dropped=%d)", 1)

        now = 59.9
        client.counter_inc("dropped")
        assert warn.call_count == 1
        now = 60.0
        client.counter_inc("dropped")
        assert warn.call_count == 2
        warn.assert_called_with("monitor task queue is full (dropped=%d)", 2)
        client.task_queue.get_nowait()()
        client.conn.root.counter_inc.assert_called_once_with("queued")


def test_concurrent_drops_are_counted_once(client, monkeypatch):
    now = 0.0
    monkeypatch.setattr(manager.time, "monotonic", lambda: now)
    client.counter_inc("queued")
    with patch.object(manager.logger, "warning") as warn:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(client.counter_inc, range(100)))
        assert warn.call_count == 1
        now = 60.0
        client.counter_inc("dropped")
        warn.assert_called_with("monitor task queue is full (dropped=%d)", 100)
