"""
agent/memory.py — Bounded, TTL-expiring in-process conversation memory.

NOTE: This store is in-process only and is NOT durable across server restarts
or multiple worker processes. For multi-worker durability, replace with Redis.
"""

from collections import OrderedDict
import os
import threading
import time
from loguru import logger

DEFAULT_MEMORY_TTL_SECONDS = 3600
DEFAULT_MAX_SESSIONS = 500


class ConversationMemory:
    """
    In-memory conversation history store with per-session TTL and max-session LRU cap.
    Not durable across restarts or multiple workers.
    """

    def __init__(
        self,
        ttl_seconds: int | None = None,
        max_sessions: int | None = None,
    ):
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else int(os.getenv("MEMORY_TTL_SECONDS", str(DEFAULT_MEMORY_TTL_SECONDS)))
        )
        self.max_sessions = (
            max_sessions
            if max_sessions is not None
            else int(os.getenv("MEMORY_MAX_SESSIONS", str(DEFAULT_MAX_SESSIONS)))
        )
        self._histories: OrderedDict[str, tuple[float, list[dict]]] = OrderedDict()
        self._lock = threading.Lock()

    def _prune_locked(self, now: float) -> None:
        expired = [sid for sid, (exp, _) in self._histories.items() if exp <= now]
        for sid in expired:
            del self._histories[sid]
        while len(self._histories) > self.max_sessions:
            self._histories.popitem(last=False)

    def add_turn(self, session_id: str, question: str, answer: str):
        """Store a completed conversation turn and refresh session TTL."""
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            _, msgs = self._histories.get(session_id, (now + self.ttl_seconds, []))
            msgs.append({"role": "user", "content": question})
            msgs.append({"role": "assistant", "content": answer})
            if len(msgs) > 20:
                msgs = msgs[-20:]
            self._histories[session_id] = (now + self.ttl_seconds, msgs)
            self._histories.move_to_end(session_id)
            count = len(msgs)

        logger.info(f"Memory: session {session_id[:8]} now has {count} messages")

    def get_history(self, session_id: str) -> list[dict]:
        """Get conversation history for a session (returns [] if expired or missing)."""
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self._histories.get(session_id)
            if entry is None:
                return []
            self._histories.move_to_end(session_id)
            return list(entry[1])

    def get_context_string(self, session_id: str) -> str:
        """Format history as a string to inject into prompts."""
        history = self.get_history(session_id)
        if not history:
            return ""

        lines = []
        for msg in history[-6:]:
            role = "Human" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")

        return "Previous conversation:\n" + "\n".join(lines) + "\n\n"

    def clear(self, session_id: str):
        """Clear history for a session."""
        with self._lock:
            if session_id in self._histories:
                del self._histories[session_id]
                logger.info(f"Memory cleared for session {session_id[:8]}")

    def get_all_sessions(self) -> list[str]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return list(self._histories.keys())


# Singleton memory store shared across all requests
memory = ConversationMemory()
