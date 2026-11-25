from uuid import uuid4

from fastapi.testclient import TestClient

from tests.support.runs import Harness, api

PREFIX = "/api/v1"


def test_investigation_lifecycle_and_session_membership() -> None:
    with TestClient(api(Harness())) as client:
        created = client.post(f"{PREFIX}/investigations", json={"title": "Night mixes"})
        assert created.status_code == 201
        investigation = created.json()
        investigation_id = investigation["id"]
        attached = client.post(
            f"{PREFIX}/sessions", json={"name": "Shared", "investigation_id": investigation_id}
        )
        separate = client.post(f"{PREFIX}/sessions", json={"name": "Separate"})

        assert attached.status_code == separate.status_code == 201
        assert attached.json()["investigation_id"] == investigation_id
        separate_id = separate.json()["investigation_id"]
        assert separate_id != investigation_id
        assert client.get(f"{PREFIX}/investigations/{investigation_id}").json() == investigation
        listed = client.get(f"{PREFIX}/investigations").json()
        assert [(item["id"], item["title"]) for item in listed] == [
            (investigation_id, "Night mixes"),
            (separate_id, "Separate"),
        ]


def test_unknown_investigation_returns_problem_details() -> None:
    missing_id = str(uuid4())
    with TestClient(api(Harness())) as client:
        read = client.get(f"{PREFIX}/investigations/{missing_id}")
        attached = client.post(
            f"{PREFIX}/sessions", json={"name": "Shared", "investigation_id": missing_id}
        )
        invalid = client.post(f"{PREFIX}/investigations", json={"title": ""})
        assert client.get(f"{PREFIX}/sessions").json() == []
        assert client.get(f"{PREFIX}/investigations").json() == []

    for response in (read, attached):
        assert response.status_code == 404
        assert response.headers["content-type"] == "application/problem+json"
        assert response.json()["detail"] == "Investigation not found"
    assert invalid.status_code == 422


def test_canonical_investigations_preserve_legacy_ids_and_contexts() -> None:
    with TestClient(api(Harness())) as client:
        legacy = client.post(f"{PREFIX}/sessions", json={"name": "Original"}).json()
        path = f"{PREFIX}/discovery/investigations"
        original = client.get(f"{path}/{legacy['id']}").json()
        assert original["id"] == legacy["id"]
        assert original["research_context_id"] == legacy["investigation_id"]
        assert "investigation_id" not in original

        shared = client.post(
            path, json={"name": "Shared", "research_context_id": original["research_context_id"]}
        ).json()
        assert shared["id"] != original["id"]
        assert shared["research_context_id"] == original["research_context_id"]

        queued = client.post(
            f"{path}/{shared['id']}/runs",
            json={
                "instructions": "More",
                "references": [{"kind": "manual", "artist": "Artist", "title": "Title"}],
                "settings": {"repeat_scope": "investigation"},
                "project_investigation_ids": [original["id"]],
            },
        )
        assert queued.status_code == 202
        run = queued.json()
        assert run["investigation_id"] == shared["id"]
        assert "session_id" not in run
        assert run["input"]["settings"]["repeat_scope"] == "investigation"
        assert client.get(f"{PREFIX}/runs/{run['id']}").json()["session_id"] == shared["id"]
        assert (
            client.get(f"{PREFIX}/discovery/runs/{run['id']}").json()["investigation_id"]
            == shared["id"]
        )
        assert client.get(f"{PREFIX}/discovery/capabilities").json() == {
            "project_repeat_scope": True
        }
