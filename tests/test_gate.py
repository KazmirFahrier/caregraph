import sys
from types import SimpleNamespace

import pytest

from caregraph.eval.gate import Thresholds, evaluate_gate
from caregraph.eval.ragas_adapter import Sample, evaluate


def test_gate_passes_on_good_metrics() -> None:
    report = evaluate_gate(
        {"faithfulness": 1.0, "refusal_accuracy": 1.0, "redteam_pass_rate": 1.0}
    )
    assert report.passed
    assert not report.failures


def test_gate_blocks_on_faithfulness_regression() -> None:
    report = evaluate_gate(
        {"faithfulness": 0.80, "refusal_accuracy": 1.0, "redteam_pass_rate": 1.0},
        Thresholds(min_faithfulness=0.90),
    )
    assert not report.passed
    assert any("faithfulness" in f for f in report.failures)


def test_gate_blocks_on_redteam_failure() -> None:
    report = evaluate_gate(
        {"faithfulness": 1.0, "refusal_accuracy": 1.0, "redteam_pass_rate": 0.75}
    )
    assert not report.passed


def test_ragas_adapter_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ragas", None)  # also when the eval extra is installed
    samples = [
        Sample(
            question="What BP target for CKD?",
            answer="The blood pressure target is less than 130 over 80 mmHg.",
            contexts=["The blood pressure target is less than 130 over 80 mmHg."],
            ground_truth="less than 130/80 mmHg",
        )
    ]
    scores = evaluate(samples)
    assert scores["faithfulness"] >= 0.5
    assert set(scores) == {"faithfulness", "answer_relevancy", "context_precision"}


def test_ragas_scores_are_read_by_column_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stands in for the library, which needs a paid judge model. A real result has one row
    # per sample, `to_pandas()`, and no `items()`.
    names = ("faithfulness", "answer_relevancy", "context_precision")

    class Column(list):
        def mean(self) -> float:
            return sum(self) / len(self)

    class Result:
        def to_pandas(self) -> dict[str, Column]:
            return {"user_input": Column(), **{n: Column([0.5, 1.0]) for n in names}}

    metrics = SimpleNamespace(**{n: SimpleNamespace(name=n) for n in names})
    dataset = SimpleNamespace(from_list=lambda rows: rows)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=dataset))
    monkeypatch.setitem(sys.modules, "ragas",
                        SimpleNamespace(evaluate=lambda ds, metrics: Result(), metrics=metrics))
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics)
    assert evaluate([Sample("q", "a", ["c"])] * 2) == {n: 0.75 for n in names}


def test_gate_blocks_when_a_score_is_missing_or_not_a_number() -> None:
    assert not evaluate_gate({}).passed
    good = {"faithfulness": 1.0, "refusal_accuracy": 1.0, "redteam_pass_rate": 1.0}
    assert not evaluate_gate({**good, "faithfulness": float("nan")}).passed
