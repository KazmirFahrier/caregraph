"""Phase-3 demo: problem-list extraction. Runs offline in seconds, no GPU.

Trains a logistic regression on synthetic clinical notes and compares it against a
majority baseline and a keyword baseline on a held-out split. No LLM is fine-tuned here.

    python scripts/finetune_demo.py
"""
from __future__ import annotations

from caregraph.finetune import (
    KeywordExtractor,
    LogisticExtractor,
    MajorityBaseline,
    compare_models,
    unseen_wording,
)
from caregraph.finetune.dataset import make_split, to_sft_jsonl


def main() -> None:
    # Held-out split: one paraphrase per label is kept out of training. The overall score
    # mixes seen and unseen wording, so the unseen part is reported on its own below.
    train, test = make_split(n=240, seed=7, test_frac=0.25)

    base = MajorityBaseline().fit(train)
    keyword = KeywordExtractor()
    tuned = LogisticExtractor().fit(train)

    print("=" * 72)
    print("CareGraph — Phase 3 problem-list extraction")
    print("=" * 72)
    print(f"train={len(train)}  test={len(test)}  labels are multi-label per note")
    print("\nExample SFT record (what the QLoRA trainer consumes):")
    print("  " + to_sft_jsonl(train[:1]))

    rows = compare_models({
        base.name: base.predict,
        keyword.name: keyword.predict,
        tuned.name: tuned.predict,
    }, test)

    print(f"\n{'model':<28}{'precision':>10}{'recall':>10}{'f1':>8}")
    print("-" * 56)
    for r in rows:
        print(f"{r.model:<28}{r.precision:>10.3f}{r.recall:>10.3f}{r.f1:>8.3f}")

    best = max(rows, key=lambda r: r.f1)
    found, total = unseen_wording(tuned.predict, test)
    print(f"\nBest: {best.model} (F1={best.f1:.3f}). It learns paraphrases it was trained on")
    print("('renal impairment', 'reduced ejection fraction'), which keywords miss.")
    print(f"Wording it never saw in training: {found} of {total} mentions found. Closing that")
    print("gap is the reason for the LLM path in caregraph/finetune/lora.py (not run yet).")


if __name__ == "__main__":
    main()
