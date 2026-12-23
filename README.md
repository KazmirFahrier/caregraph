# CareGraph

A HIPAA-aware clinical question-answering agent on synthetic FHIR data: **RAG with
citations and a grounding gate, a LangGraph-style agent over MCP-style tools, a
clinician approval step for treatment questions, pattern-based PHI redaction, and an
evaluation gate in CI.** The core has no dependencies. A Qdrant adapter is included, and
a QLoRA script is written but not yet run.

All patient data is **synthetic** (Synthea-style). No real PHI ever enters the repo.

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Synthetic FHIR data + guideline corpus | ✅ implemented |
| 1 | Clinical RAG + vector store interface (in-memory, Qdrant) + PHI redaction | ✅ implemented |
| 2 | LangGraph-style agent + MCP-style tools + human-in-the-loop | ✅ implemented |
| 3 | Problem-list extraction: logistic regression against two baselines | ✅ implemented |
| 3 | LoRA/QLoRA fine-tuning of an LLM | 📝 script written, not run |
| 4 | Ragas-style metrics + adversarial red-team + CI regression gate | ✅ implemented |
| 5 | FastAPI serving + in-process tracing + audit log | ✅ implemented |
| 5 | Docker/K8s files | 📝 written, not deployed |
| 6 | HIPAA hardening (deeper access control, threat model) | 🔜 planned |

Five dedicated defect-finding passes (`AUDIT.md` … `AUDIT5.md`) surfaced 27 issues — a
red CI, a PHI redactor wrong in both directions, hardcoded tool inputs, dead tool
paths, an actionable recommendation that leaked past the human-in-the-loop gate, on-
topic retrieved content that poisoned cited answers, tool outputs that leaked dates
past the PHI gate, a union-based grounding metric that would pass a real-LLM
recombination, and a sign-off gate with no clinician identity. Each pass re-audited the
code the previous one changed; the HIGH-severity count fell to zero by the fourth pass (trend: HIGH 2 → 1 → 1 → 0 → 0),
and later findings shifted from bugs to design/policy hardening.

A later review ran the code from the outside, over HTTP and with a model that
misbehaves, and found more: every POST endpoint returned 422, withheld advice leaked
through `tool_calls`, and the grounding score skipped two-digit numbers, so the example
in `AUDIT5.md` still scored 1.0. Those are fixed and have tests.

## Known limits

- **Grounding is word overlap plus numbers.** It cannot see negation: "avoid" and "do not
  avoid" score the same. An off-topic question that shares a word with a guideline can
  get an answer. Both need a language model or real embeddings.
- **The extraction model does not generalize.** F1 is 0.860 overall, and it finds 0 of 27
  mentions in wording it was not trained on (`scripts/finetune_demo.py`).
- **The review trigger is a word list.** It holds some harmless questions and can miss
  unusual wording. A plain stroke-risk question still shows what the score means for
  anticoagulation without review. That line carries a tool tag and no citation: the rule
  "no source, no answer" belongs to the RAG pipeline, not to the agent.
- **There is no login.** `approver_id` is recorded as given, not verified.
- **PHI redaction is pattern-based.** Names, street addresses, short dates such as "3/14"
  and most other identifiers are not detected, and the check before output repeats the
  same patterns.
- **The audit log and paused runs live in memory** and are lost on restart.
- **Traces are returned with each response** and are not sent to Phoenix.

## Design principle (carried over from campaign-copilot)

**Claims must be checkable; failures must be loud.** The PHI redactor blocks rather
than logs. The RAG answer contract requires citations or refuses. The eval oracle
must score perfectly on a known-answer set or the harness is measuring itself.

## Quickstart

```bash
python -m pip install -e .          # needed once; installs no other packages
python scripts/demo.py              # Phase-1 RAG demo, no API keys needed
python scripts/agent_demo.py        # Phase-2 agent + MCP tools + human-in-the-loop
python scripts/finetune_demo.py     # Phase-3 problem-list extraction (offline, no GPU)
python scripts/eval_gate.py         # Phase-4 eval + red-team CI gate (exit 1 on regression)
python scripts/serve_demo.py        # Phase-5 service core + trace spans (offline)
uvicorn caregraph.serve.app:app     # Phase-5 real API (needs: pip install -e ".[serve]")
python -m pip install -e ".[dev]"   # test and lint tools
python -m pytest -q                 # 191 tests
ruff check src tests && mypy --strict src/caregraph   # both clean
```

The core slice runs with **zero external services and no API keys** via a
deterministic scripted LLM and a hashing embedder. For Qdrant, install
`caregraph[qdrant]` and set `CAREGRAPH_VECTOR_BACKEND=qdrant` and `QDRANT_URL`. A real
LLM, real embeddings and Presidio have interfaces to fit behind, and no adapters yet.

Set `CAREGRAPH_API_KEY` before exposing the API. Without it every caller is accepted.

## Layout

```
src/caregraph/
  llm/          provider-agnostic LLM client + deterministic ScriptedClient
  phi/          PHI redaction guardrail (regular expressions)
  data/         FHIR models + synthetic patient/guideline generation
  rag/          embeddings, vector store (InMemory + Qdrant adapter), pipeline
  tools/        MCP-style tool server + clinical tools (FHIR, ICD-10, eGFR, CHA2DS2-VASc)
  agent/        LangGraph-style state machine + clinical agent (human-in-the-loop)
  finetune/     synthetic dataset, trainable extractor + baselines, QLoRA script (not run)
  eval/         Ragas-style metrics + adapter, red-team suite, CI regression gate
  obs/          in-process tracer (retrieve/generate spans)
  serve/        framework-free service core + FastAPI shell + audit log

Deployment: Dockerfile, docker-compose.yml (api + Qdrant + Phoenix),
deploy/k8s/ (Deployment, Service, NetworkPolicy that limits egress).
```
