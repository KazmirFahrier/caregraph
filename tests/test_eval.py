from caregraph.data import guideline_corpus
from caregraph.eval import EvalCase, faithfulness, run_eval
from caregraph.llm import ScriptedClient
from caregraph.rag import ClinicalRAG, Document, HashingEmbedder, InMemoryVectorStore


def test_faithfulness_oracle() -> None:
    ctx = ["The blood pressure target is less than 130 over 80 mmHg."]
    assert faithfulness("The target is less than 130 over 80 mmHg.", ctx) == 1.0
    assert faithfulness("The patient should take aspirin daily.", ctx) < 0.5


def test_faithfulness_is_per_document_not_union() -> None:
    # AUDIT5 A5-M1: a claim whose terms are split across two docs (neither supports it
    # alone) must NOT score as faithful. Union-based scoring returned 1.0 here.
    contexts = [
        "Aspirin reduces stroke risk in eligible patients.",
        "Warfarin requires regular monitoring of levels.",
    ]
    claim = "Aspirin warfarin combination reduces monitoring."
    assert faithfulness(claim, contexts) == 0.0


def test_harness_scores_and_refusals() -> None:
    store = InMemoryVectorStore(HashingEmbedder(dim=256))
    rag = ClinicalRAG(store=store, llm=ScriptedClient())
    rag.ingest([Document(g["doc_id"], g["text"], {}, trust="trusted") for g in guideline_corpus()])

    cases = [
        EvalCase("What BP target is recommended for CKD?", "less than 130/80 mmHg"),
        EvalCase("What is the capital of France?", "", must_refuse=True),
    ]
    result = run_eval(rag, cases)
    assert result.n == 2
    assert result.refusal_accuracy == 1.0
    assert result.faithfulness >= 0.5


def test_faithfulness_checks_every_number() -> None:
    corpus = [g["text"] for g in guideline_corpus()]
    assert faithfulness("Stage 3a is an eGFR of 45 to 59 mL/min/1.73m2.", corpus) == 1.0
    assert faithfulness("Stage 3a is an eGFR of 15 to 29 mL/min/1.73m2.", corpus) == 0.0
    # Written differently, the same number.
    assert faithfulness("The eGFR value is 38.", ["display=eGFR; value=38.0"]) == 1.0
    # A number in brackets is still a claim. Only source tags are skipped.
    assert faithfulness("Stage 3a is an eGFR of [15 to 29] mL/min/1.73m2.", corpus) == 0.0


def test_number_from_another_document_does_not_count() -> None:
    # The example given in AUDIT5 A5-M1. It still scored 1.0 after that fix.
    contexts = ["The blood pressure target is below 130.",
                "Systolic reached 200 mmHg during the crisis."]
    assert faithfulness("The blood pressure target is 200 mmHg.", contexts) == 0.0
