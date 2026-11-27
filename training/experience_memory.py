"""Concurrent, provenance-aware episodic store for parallel NOL research workers.

This is external experiment memory, not a neural layer or training objective.
Records are immutable and may be retrieved as context by a later worker. They
must never be treated as positive token targets or verified facts by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Iterable, Optional


@dataclass(frozen=True)
class Experience:
    record_id: str
    task_key: str
    content: str
    status: str = "unverified"
    scope: str = "general"
    provenance: str = ""
    confidence: float = 0.0
    embedding: Optional[tuple[float, ...]] = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedExperience:
    experience: Experience
    similarity: float


class ExperienceMemory:
    """SQLite-WAL memory safe for concurrent independent worker processes.

    Writes are append-only and idempotent by record_id. Retrieval ranks by
    cosine similarity when embeddings are supplied, with an exact task-key
    bonus. Without embeddings, exact task-key matches are returned only.
    """

    STATUSES = {"unverified", "candidate", "verified", "refuted"}

    def __init__(self, path: str | Path, *, timeout: float = 30.0):
        self.path = str(path)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS experiences (
                    record_id TEXT PRIMARY KEY,
                    task_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    embedding TEXT,
                    tags TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiences_task "
                "ON experiences(task_key, scope)"
            )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=self.timeout)
        db.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
        return db

    @contextmanager
    def _connection(self):
        """Commit/rollback transactions and always close the SQLite handle."""
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _validate_embedding(embedding):
        if embedding is None:
            return None
        values = tuple(float(value) for value in embedding)
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("embedding must contain finite values")
        return values

    def add(self, experience: Experience) -> bool:
        if not experience.record_id or not experience.task_key or not experience.content:
            raise ValueError("record_id, task_key and content must be non-empty")
        if experience.status not in self.STATUSES:
            raise ValueError(f"status must be one of {sorted(self.STATUSES)}")
        if not 0.0 <= float(experience.confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        embedding = self._validate_embedding(experience.embedding)
        payload = (
            experience.record_id, experience.task_key, experience.content,
            experience.status, experience.scope, experience.provenance,
            float(experience.confidence),
            json.dumps(embedding) if embedding is not None else None,
            json.dumps(sorted(set(experience.tags))),
        )
        with self._connection() as db:
            cursor = db.execute("""
                INSERT OR IGNORE INTO experiences
                (record_id, task_key, content, status, scope, provenance,
                 confidence, embedding, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, payload)
            if cursor.rowcount == 1:
                return True
            existing = db.execute(
                "SELECT task_key, content, status, scope, provenance, confidence, embedding, tags "
                "FROM experiences WHERE record_id = ?",
                (experience.record_id,),
            ).fetchone()
            if existing is None or existing != payload[1:]:
                raise ValueError("record_id already exists with different experience content")
            return False

    @staticmethod
    def _cosine(left, right):
        if len(left) != len(right):
            return None
        # Scale before squaring so finite but very large embeddings cannot
        # overflow their norms and produce NaN similarities.
        left_scale = max(abs(value) for value in left)
        right_scale = max(abs(value) for value in right)
        if left_scale == 0.0 or right_scale == 0.0:
            return 0.0
        left_unit = tuple(value / left_scale for value in left)
        right_unit = tuple(value / right_scale for value in right)
        left_norm = math.sqrt(sum(value * value for value in left_unit))
        right_norm = math.sqrt(sum(value * value for value in right_unit))
        similarity = sum(a * b for a, b in zip(left_unit, right_unit)) / (left_norm * right_norm)
        return max(-1.0, min(1.0, similarity))

    def retrieve(
        self, task_key: str, *, embedding: Optional[Iterable[float]] = None,
        scope: str = "general", limit: int = 5, include_unverified: bool = True,
    ) -> list[RetrievedExperience]:
        if not task_key or limit < 1:
            raise ValueError("task_key must be non-empty and limit must be >= 1")
        query_embedding = self._validate_embedding(embedding)
        with self._connection() as db:
            rows = db.execute("""
                SELECT record_id, task_key, content, status, scope, provenance,
                       confidence, embedding, tags
                FROM experiences WHERE scope = ?
            """, (scope,)).fetchall()

        results = []
        for row in rows:
            (record_id, key, content, status, item_scope, provenance,
             confidence, encoded_embedding, encoded_tags) = row
            if not include_unverified and status != "verified":
                continue
            stored_embedding = tuple(json.loads(encoded_embedding)) if encoded_embedding else None
            if query_embedding is not None and stored_embedding is not None:
                similarity = self._cosine(query_embedding, stored_embedding)
                if similarity is None:
                    continue
            elif key == task_key:
                similarity = 1.0
            else:
                continue
            if key == task_key:
                similarity = min(1.0, similarity + 0.05)
            item = Experience(
                record_id=record_id, task_key=key, content=content, status=status,
                scope=item_scope, provenance=provenance, confidence=confidence,
                embedding=stored_embedding, tags=tuple(json.loads(encoded_tags)),
            )
            results.append(RetrievedExperience(item, float(similarity)))
        results.sort(key=lambda result: (-result.similarity, result.experience.record_id))
        return results[:limit]

    def count(self) -> int:
        with self._connection() as db:
            return int(db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0])


def stable_record_id(task_key: str, content: str, provenance: str = "") -> str:
    """Generate an idempotency key without depending on process-local state."""
    raw = json.dumps(
        [task_key, content, provenance], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
