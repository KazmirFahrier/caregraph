"""FastAPI shell over `CareGraphService`.

Import-guarded so the core installs/tests without FastAPI. Run the service with:

    pip install "caregraph[serve]"
    uvicorn caregraph.serve.app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health         liveness probe: the process is up
    GET  /ready          readiness probe: the vector store answers a search
    GET  /tools          MCP tools/list passthrough
    POST /ask            grounded clinical RAG answer + trace
    POST /agent/ask      full agent run; actionable requests return a resume_token
                         and a withheld answer (no recommendation leaks)
    POST /agent/review   what a clinician must read before signing: draft + evidence
    POST /agent/approve  clinician sign-off that resumes an interrupted run
"""
# No `from __future__ import annotations` here. It turns the annotations into strings,
# and FastAPI cannot resolve `Query` or `Approval` from a string because they are
# defined inside `create_app`. Every POST then fails with 422.
from typing import Any

from caregraph.serve.pending import PendingStoreFull
from caregraph.serve.service import build_default_service


def create_app() -> Any:
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
        from pydantic import BaseModel
    except ImportError as exc:  # pragma: no cover - only without the serve extra
        raise RuntimeError("The API needs pip install 'caregraph[serve]'") from exc

    import os

    app = FastAPI(title="CareGraph", version="0.1.0")
    service = build_default_service()
    api_key = os.getenv("CAREGRAPH_API_KEY")

    def require_auth(x_api_key: str | None = Header(default=None)) -> str:
        # A5-L1: gate every data endpoint. If CAREGRAPH_API_KEY is unset the caller
        # identity is "anonymous" (dev only) — set the key before any real PHI flows.
        if api_key is not None and x_api_key != api_key:
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        return x_api_key or "anonymous"

    class Query(BaseModel):
        question: str

    class Review(BaseModel):
        resume_token: str
        approver_id: str  # same identity rule as Approval

    class Approval(BaseModel):
        resume_token: str
        approved: bool = True
        approver_id: str  # authenticated clinician identity (A5-M2), required

    @app.get("/health")
    def health() -> dict[str, str]:
        return service.health()

    @app.get("/ready")
    def ready() -> dict[str, str]:
        if not service.ready():
            raise HTTPException(status_code=503, detail="vector store is not answering")
        return {"status": "ready"}

    @app.get("/tools")
    def tools(_: str = Depends(require_auth)) -> list[dict[str, Any]]:
        return service.list_tools()

    @app.post("/ask")
    def ask(q: Query, _: str = Depends(require_auth)) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(service.ask(q.question))

    @app.post("/agent/ask")
    def agent_ask(q: Query, _: str = Depends(require_auth)) -> dict[str, Any]:
        try:
            return service.agent_ask(q.question)
        except PendingStoreFull as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/agent/review")
    def agent_review(r: Review, _: str = Depends(require_auth)) -> dict[str, Any]:
        try:
            return service.review(r.resume_token, r.approver_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.post("/agent/approve")
    def agent_approve(a: Approval, _: str = Depends(require_auth)) -> dict[str, Any]:
        try:
            return service.approve(a.resume_token, a.approved, a.approver_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    return app


# Module-level ASGI app for `uvicorn caregraph.serve.app:app`.
# Without the serve extra the module still imports, with nothing to serve. Any other
# failure (no Qdrant client, database unreachable) must stop the process, not leave
# an empty app that answers every request with a 500.
try:
    import fastapi  # noqa: F401
except ImportError:
    app = None
else:
    app = create_app()
