from concurrent.futures import ThreadPoolExecutor

import pytest

from training.experience_memory import Experience, ExperienceMemory, stable_record_id


def test_experience_memory_is_idempotent_and_retrievable(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    item = Experience(
        record_id="r1", task_key="ordering:A:B", content="A precedes B",
        status="candidate", provenance="synthetic-test", confidence=0.7,
        embedding=(1.0, 0.0), tags=("ordering",),
    )
    assert memory.add(item)
    assert not memory.add(item)
    results = memory.retrieve("ordering:A:B", embedding=(1.0, 0.0))
    assert len(results) == 1
    assert results[0].experience.content == "A precedes B"
    assert results[0].similarity == 1.0
    assert memory.count() == 1


def test_memory_does_not_mix_scopes_or_claim_unverified_records(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    memory.add(Experience(
        record_id="u", task_key="puzzle:1", content="unverified result",
        status="unverified", scope="puzzles",
    ))
    memory.add(Experience(
        record_id="c", task_key="puzzle:1", content="candidate result",
        status="candidate", scope="puzzles",
    ))
    memory.add(Experience(
        record_id="v", task_key="puzzle:1", content="verified result",
        status="verified", scope="puzzles",
    ))
    assert memory.retrieve("puzzle:1", scope="other") == []
    verified = memory.retrieve(
        "puzzle:1", scope="puzzles", include_unverified=False
    )
    assert [item.experience.status for item in verified] == ["verified"]


def test_memory_supports_concurrent_idempotent_writes(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    item = Experience(
        record_id="shared", task_key="same", content="shared discovery",
        status="candidate", scope="parallel",
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: memory.add(item), range(32)))
    assert sum(results) == 1
    assert memory.count() == 1


def test_embedding_dimensions_must_match_for_similarity(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    memory.add(Experience(
        record_id="x", task_key="x", content="x", embedding=(1.0, 0.0)
    ))
    assert memory.retrieve("other", embedding=(1.0, 0.0, 0.0)) == []


def test_stable_record_id_is_deterministic():
    assert stable_record_id("k", "c", "p") == stable_record_id("k", "c", "p")
    assert stable_record_id("k", "c", "p") != stable_record_id("k", "different", "p")


def test_invalid_memory_records_are_rejected(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    with pytest.raises(ValueError):
        memory.add(Experience(
            record_id="bad", task_key="k", content="c",
            status="verified", confidence=1.5,
        ))



def test_memory_rejects_reuse_of_record_id_with_different_content(tmp_path):
    memory = ExperienceMemory(tmp_path / "memory.sqlite3")
    original = Experience(
        record_id="immutable", task_key="task", content="first record",
        provenance="source-a",
    )
    conflicting = Experience(
        record_id="immutable", task_key="task", content="different record",
        provenance="source-b",
    )
    assert memory.add(original)
    with pytest.raises(ValueError, match="different experience content"):
        memory.add(conflicting)



def test_cosine_similarity_handles_large_finite_embeddings():
    similarity = ExperienceMemory._cosine((1e308, 1e308), (1e308, 0.0))
    assert similarity == pytest.approx(2 ** -0.5)



def test_memory_honors_configured_sqlite_busy_timeout(tmp_path):
    memory = ExperienceMemory(tmp_path / "timeout.sqlite3", timeout=1.5)
    with memory._connection() as db:
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 1500
