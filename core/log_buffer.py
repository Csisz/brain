"""
In-memory ring buffer for structured log events.
The structlog processor in main.py pushes every log record here.
The /logs endpoint serves them to the UI for real-time display.
"""
import time
from collections import deque
from typing import Any, Dict, List

_buffer: deque = deque(maxlen=500)


def push(record: Dict[str, Any]) -> None:
    _buffer.append(record)


def since(cursor: float) -> List[Dict[str, Any]]:
    return [r for r in list(_buffer) if r.get("_t", 0) > cursor]


def recent(n: int = 150) -> List[Dict[str, Any]]:
    items = list(_buffer)
    return items[-n:]
