import json

from rag_project.config import PROJECT_ROOT
from rag_project.evaluation import EvalCase, evaluate, load_dataset, save_report


def test_golden_dataset_is_valid():
    cases = load_dataset(PROJECT_ROOT / "eval" / "golden.jsonl")
    assert len(cases) >= 10
    assert len({c.id for c in cases}) == len(cases)
    for case in cases:
        if case.answerable:
            assert case.expected_source and case.must_contain


CASES = [
    EvalCase(id="vac", question="How many vacation days?", expected_source="handbook.txt",
             must_contain=["20 days"], answer_keywords=["20"]),
    EvalCase(id="none", question="Quantum chromodynamics lattice?", answerable=False),
]


def test_evaluate_full(pipeline, tmp_path):
    report = evaluate(pipeline, CASES)
    m = report["metrics"]
    assert m["hit_rate"] == 1.0 and m["mrr"] == 1.0
    assert m["answer_accuracy"] == 1.0 and m["refusal_accuracy"] == 1.0
    path = save_report(report, tmp_path)
    assert json.loads(path.read_text())["config"]["prompt_version"] == "v1"


def test_evaluate_retrieval_only_does_not_call_llm(pipeline, fake_llm):
    report = evaluate(pipeline, CASES, retrieval_only=True)
    assert report["metrics"]["hit_rate"] == 1.0
    assert fake_llm.prompts == []
