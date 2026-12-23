"""The API over real HTTP requests. The other service tests call the Python class directly,
which is how a broken request model once went unnoticed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from caregraph.serve import app as app_module  # noqa: E402

ACTIONABLE = "Should we prescribe an ACE inhibitor and start it today?"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("CAREGRAPH_API_KEY", raising=False)
    return TestClient(app_module.create_app())


def test_ask_answers_over_http(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "What blood pressure target is recommended for CKD?"})
    assert r.status_code == 200
    assert r.json()["citations"]


def test_api_description_is_served(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/ask", "/agent/ask", "/agent/review", "/agent/approve"} <= set(paths)


def test_review_then_approve_over_http(client: TestClient) -> None:
    token = client.post("/agent/ask", json={"question": ACTIONABLE}).json()["resume_token"]
    who = {"resume_token": token, "approver_id": "dr_rivera"}
    shown = client.post("/agent/review", json=who)
    released = client.post("/agent/approve", json=who)
    assert shown.status_code == released.status_code == 200
    # The clinician signs exactly the text that is released.
    assert shown.json()["answer"] == released.json()["answer"]


def test_unknown_token_and_blank_approver_are_rejected(client: TestClient) -> None:
    for path in ("/agent/review", "/agent/approve"):
        assert client.post(path, json={"resume_token": "x", "approver_id": "dr"}).status_code == 404
        assert client.post(path, json={"resume_token": "x", "approver_id": " "}).status_code == 401


def test_every_data_endpoint_needs_the_key_when_one_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREGRAPH_API_KEY", "right")
    client = TestClient(app_module.create_app())
    q = {"question": "What blood pressure target is recommended for CKD?"}
    assert client.get("/tools").status_code == 401
    for path in ("/ask", "/agent/ask", "/agent/review", "/agent/approve"):
        assert client.post(path, json=q, headers={"x-api-key": "wrong"}).status_code == 401
    assert client.post("/ask", json=q, headers={"x-api-key": "right"}).status_code == 200


def test_ready_reports_a_dead_vector_store(monkeypatch: pytest.MonkeyPatch) -> None:
    from caregraph.serve import build_default_service

    service = build_default_service()
    monkeypatch.setattr(app_module, "build_default_service", lambda: service)
    client = TestClient(app_module.create_app())
    assert client.get("/ready").status_code == 200

    def down(*_: object, **__: object) -> None:
        raise ConnectionError("database is gone")

    monkeypatch.setattr(service._store, "search", down)
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200  # the process itself is still fine


def test_full_review_queue_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from caregraph.serve import build_default_service

    service = build_default_service()
    service._pending.maxsize = 1
    monkeypatch.setattr(app_module, "build_default_service", lambda: service)
    client = TestClient(app_module.create_app())
    first = client.post("/agent/ask", json={"question": ACTIONABLE})
    assert client.post("/agent/ask", json={"question": ACTIONABLE}).status_code == 503
    # The run that was already waiting is still there.
    who = {"resume_token": first.json()["resume_token"], "approver_id": "dr_rivera"}
    assert client.post("/agent/review", json=who).status_code == 200


def test_startup_failure_stops_the_process() -> None:
    # A bad configuration used to leave `app = None`, and the server started anyway.
    import os
    import subprocess
    import sys

    env = {**os.environ, "CAREGRAPH_VECTOR_BACKEND": "qdrant"}
    env.pop("QDRANT_URL", None)
    run = subprocess.run([sys.executable, "-c", "import caregraph.serve.app"],
                         env=env, capture_output=True, text=True)
    assert run.returncode != 0
    assert "QDRANT_URL" in run.stderr
