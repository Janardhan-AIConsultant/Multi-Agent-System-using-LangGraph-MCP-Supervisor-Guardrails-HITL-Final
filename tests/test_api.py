"""The HTTP endpoints."""

from fastapi.testclient import TestClient

from tripmate.api import app

client = TestClient(app)


def test_pages_and_health_check():
    assert client.get("/").status_code == 200
    assert client.get("/static/script.js").status_code == 200
    assert client.get("/health").json()["status"] == "ok"


def test_draft_revision_then_final(app_graph):
    draft = client.post("/api/travel", json={"message": "Trip to Lima", "thread_id": "api"}).json()
    revised = client.post(
        "/api/travel/approve", json={"thread_id": "api", "approved": False, "feedback": "cheaper"}
    ).json()
    final = client.post("/api/travel/approve", json={"thread_id": "api", "approved": True}).json()

    assert draft["requires_approval"] and revised["requires_approval"]
    assert final["requires_approval"] is False and final["answer"] == "FINAL"


def test_empty_message_is_refused():
    assert client.post("/api/travel", json={"message": "  "}).status_code == 400


def test_rejection_needs_feedback():
    response = client.post("/api/travel/approve", json={"thread_id": "api", "approved": False})

    assert response.status_code == 400
