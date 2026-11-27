import json

import pytest

from app.services.container import build_services
from evaluation.dataset import available_datasets, load_dataset
from evaluation.judge import Judge, parse_verdict
from evaluation.metrics import (
    citation_check,
    extract_citations,
    file_recall,
    hit_at_k,
    keyword_coverage,
    reciprocal_rank,
)
from evaluation.report import render_markdown, summarise
from evaluation.runner import ALL_SYSTEMS, BenchmarkRunner
from tests.conftest import FakeEmbedder, FakeGenerator

# -- metrics ------------------------------------------------------------------


def test_retrieval_metrics():
    found = ["a/x.py", "a/x.py", "b/y.py", "c/z.py"]
    assert file_recall(found, ["b/y.py", "d/w.py"]) == 0.5
    assert file_recall(found, ["y.py"]) == 1.0  # suffix match
    assert hit_at_k(found, ["c/z.py"], 3) == 1.0  # distinct files: x, y, z
    assert hit_at_k(found, ["c/z.py"], 2) == 0.0
    assert reciprocal_rank(found, ["c/z.py"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(found, ["nope.py"]) == 0.0


def test_citations_and_keywords():
    answer = "See `src/a.py:10-20`, also `b.py:3` and `missing.py:1-2`, plus `src/a.py:900-905`. Not code: `x = 1`."
    citations = extract_citations(answer)
    assert citations == [("src/a.py", 10, 20), ("b.py", 3, 3), ("missing.py", 1, 2), ("src/a.py", 900, 905)]
    cited, invalid = citation_check(citations, {"src/a.py": 100, "lib/b.py": 50})
    assert cited == ["src/a.py", "lib/b.py"] and invalid == 2  # missing file + past end of file
    # Bare paths: repository files count as cited, other dotted words are ignored.
    bare = extract_citations("Defined in `lib/b.py`, configured by `setup.cfg`; calls `self.sign`.")
    assert bare == [("lib/b.py", 0, 0), ("setup.cfg", 0, 0), ("self.sign", 0, 0)]
    assert citation_check(bare, {"src/a.py": 100, "lib/b.py": 50}) == (["lib/b.py"], 0)
    assert keyword_coverage("Uses HMAC with SHA1", ["hmac", "sha1", "md5"]) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "reply,score",
    [
        ('{"score": 2, "reason": "ok"}', 2),
        ('Sure: {"score": "1", "reason": "partial"}', 1),
        ("Score: 0 because it is wrong", 0),
        ("I cannot decide", None),
        ('{"score": 7}', None),
    ],
)
def test_parse_verdict(reply, score):
    assert parse_verdict(reply).score == score


def test_judge_handles_empty_answers_and_failures():
    assert Judge(FakeGenerator()).grade("q", "ref", "  ").score == 0

    class Broken:
        def stream(self, *a):
            raise RuntimeError("down")
            yield  # pragma: no cover

    verdict = Judge(Broken()).grade("q", "ref", "answer")
    assert verdict.score is None and "down" in verdict.reason


# -- datasets -------------------------------------------------------------------


def test_shipped_datasets_are_valid():
    datasets = [load_dataset(p) for p in available_datasets().values()]
    assert {d.name for d in datasets} >= {"itsdangerous", "ky"}
    ids = [q.id for d in datasets for q in d.questions]
    assert len(ids) == len(set(ids)) and len(ids) >= 30
    for d in datasets:
        assert d.revision and d.repo.count("/") == 1
        assert {q.category for q in d.questions} == {"locate", "explain", "trace", "architecture"}


def test_dataset_validation(tmp_path):
    bad = {
        "name": "x",
        "repo": "a/b",
        "revision": "1",
        "questions": [{"id": "q1", "category": "vibes", "question": "?", "expected_files": ["a.py"], "reference": "r"}],
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="unknown category"):
        load_dataset(path)


# -- end to end on the fixture repository ----------------------------------------------


def test_benchmark_runs_every_system_and_reports(settings, fake_clone, tmp_path):
    dataset_file = tmp_path / "sample.json"
    dataset_file.write_text(
        json.dumps(
            {
                "name": "sample",
                "repo": "acme/sample",
                "revision": "v1",
                "questions": [
                    {
                        "id": "s-1",
                        "category": "locate",
                        "question": "Where is authenticate_user defined?",
                        "expected_files": ["pkg/core.py"],
                        "reference": "In pkg/core.py.",
                        "must_mention": ["core.py"],
                    },
                    {
                        "id": "s-2",
                        "category": "explain",
                        "question": "What does slugify do?",
                        "expected_files": ["pkg/utils.py"],
                        "reference": "Lowercases and replaces spaces.",
                        "must_mention": ["lower"],
                    },
                ],
            }
        )
    )
    dataset = load_dataset(dataset_file)
    services = build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=fake_clone)
    runner = BenchmarkRunner(services, Judge(services.generator), log=lambda _msg: None, clone=fake_clone)
    try:
        results = runner.run(dataset, list(ALL_SYSTEMS))
    finally:
        services.indexer.shutdown()

    assert len(results) == 2 * len(ALL_SYSTEMS)
    assert not [r for r in results if r.error]
    by = {(r.question_id, r.system): r for r in results}
    assert by[("s-1", "hybrid")].recall == 1.0  # exact identifier: keyword search finds it
    assert by[("s-1", "graphrag")].hit_at_5 == 1.0
    fast = by[("s-1", "fast")]
    assert fast.answer and fast.cited_files == ["pkg/core.py"] and fast.invalid_citations == 0
    assert fast.citation_recall == 1.0 and fast.keyword_coverage == 1.0 and fast.judge_score == 1.0
    assert by[("s-1", "deep")].steps >= 1
    assert by[("s-1", "vector")].answer is None and by[("s-1", "vector")].judge_score is None
    assert fake_clone.calls  # the pinned revision was cloned through the injected clone

    summary = summarise(results)
    assert set(summary) == set(ALL_SYSTEMS) and summary["fast"]["judge"] == 1.0
    report = render_markdown(
        results, {"date": "today", "commit": "abc", "embedder": "fake", "revisions": {"sample": "acme/sample@v1"}}
    )
    assert "## Retrieval" in report and "## Answers" in report and "| `graphrag` |" in report
    assert "## File recall by question type" in report


def test_regrade_grades_saved_answers_with_another_judge(tmp_path, settings, monkeypatch):
    import evaluation.__main__ as cli

    class GoodJudge(FakeGenerator):
        def stream(self, system, history, prompt):
            yield '{"score": 2, "reason": "matches"}'

    monkeypatch.setattr(cli, "generation_status", lambda s: (True, None))
    monkeypatch.setattr(cli, "build_provider", lambda s: GoodJudge())
    question = load_dataset(available_datasets()["itsdangerous"]).questions[0]
    saved = {
        "meta": {
            "date": "d",
            "commit": "c",
            "revisions": {},
            "embedder": "e",
            "generator": "g",
            "judge": "old",
            "systems": ["fast"],
        },
        "results": [
            {
                "dataset": "itsdangerous",
                "question_id": question.id,
                "category": question.category,
                "system": "fast",
                "files": [],
                "n_chunks": 0,
                "recall": 0.0,
                "hit_at_5": 0.0,
                "mrr": 0.0,
                "latency_s": 1.0,
                "answer": "An answer",
                "judge_score": 0.0,
            },
        ],
    }
    report = tmp_path / "run.json"
    report.write_text(json.dumps(saved))
    assert cli.regrade([str(report)], settings, str(tmp_path / "out")) == 0
    (out,) = (tmp_path / "out").glob("*.json")
    regraded = json.loads(out.read_text())
    assert regraded["results"][0]["judge_score"] == 1.0
    assert regraded["meta"]["judge"].endswith(settings.generation_model)


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    ("argv", "llm_up", "expected"),
    [
        (["--retrieval-only"], True, False),  # retrieval-only runs stay LLM-free...
        (["--retrieval-only", "--expand"], True, True),  # ...unless asked
        (["--systems", "graphrag,fast"], True, True),  # full runs follow EXPAND_QUERIES (on)
    ],
)
def test_query_expansion_in_benchmark_runs(monkeypatch, tmp_path, argv, llm_up, expected):
    import evaluation.__main__ as cli

    seen = {}

    def capture(settings, embedder, with_llm):
        seen["expand"] = settings.expand_queries
        raise _Stop

    monkeypatch.setenv("EXPAND_QUERIES", "true")
    cli.get_settings.cache_clear()
    monkeypatch.setattr(cli, "generation_status", lambda s: (llm_up, None if llm_up else "down"))
    monkeypatch.setattr(cli, "build_benchmark_services", capture)
    with pytest.raises(_Stop):
        cli.main([*argv, "--datasets", "chi", "--data-dir", str(tmp_path)])
    cli.get_settings.cache_clear()
    assert seen["expand"] is expected


def test_expand_needs_the_chat_model(monkeypatch, tmp_path):
    import evaluation.__main__ as cli

    monkeypatch.setattr(cli, "generation_status", lambda s: (False, "Ollama is not running"))
    with pytest.raises(SystemExit):
        cli.main(["--retrieval-only", "--expand", "--data-dir", str(tmp_path)])
