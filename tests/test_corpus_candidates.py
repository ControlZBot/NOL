from tools.check_corpus_candidates import inspect_candidates


def test_candidate_registry_has_at_least_thirty_structurally_valid_candidates():
    report = inspect_candidates("data/corpus_candidates.csv")
    assert report["candidate_count"] >= 30
    assert report["structural_screen_passed"]
    assert report["rights_reviewed_count"] == 0
    assert report["research_ready"] is False
