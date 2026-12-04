from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from mixhound.api.trace_viewer import build_trace_viewer
from mixhound.infrastructure.storage.trace_reader import TraceReader


class _TraceReader(TraceReader):
    def __init__(self, root: Path, runs: list[dict[str, object]]) -> None:
        super().__init__(root)
        self._runs = runs

    def runs(self) -> list[dict[str, object]]:
        return self._runs


def test_live_is_public_without_an_archive(tmp_path: Path) -> None:
    with TestClient(build_trace_viewer(TraceReader(tmp_path), "password")) as client:
        response = client.get("/live")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("auth", [None, ("other", "password"), ("mixhound", "incorrect")])
def test_archive_routes_require_valid_credentials(
    tmp_path: Path, auth: tuple[str, str] | None
) -> None:
    run_id = uuid4()
    with TestClient(build_trace_viewer(TraceReader(tmp_path), "password")) as client:
        for path in ("/", f"/runs?run_id={run_id}", f"/runs/{run_id}"):
            response = client.get(path, auth=auth, follow_redirects=False)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Basic"


def test_run_picker_shows_matching_runs_and_opens_selection(tmp_path: Path) -> None:
    run_id, other_id = uuid4(), uuid4()
    reader = _TraceReader(
        tmp_path,
        [
            {"id": run_id, "model": "test <model>", "status": "completed"},
            {"id": other_id, "model": "other", "status": "failed"},
        ],
    )
    with TestClient(build_trace_viewer(reader, "password")) as client:
        auth = ("mixhound", "password")
        page = client.get("/", auth=auth)
        assert '<select name="run_id" required>' in page.text
        assert f'<option value="{other_id}">' in page.text
        filtered = client.get("/", params={"q": "completed"}, auth=auth)
        assert f'<option value="{run_id}">' in filtered.text
        assert f'<option value="{other_id}">' not in filtered.text
        assert "test &lt;model&gt;" in filtered.text
        selected = client.get(
            "/runs", params={"run_id": str(run_id)}, auth=auth, follow_redirects=False
        )
        assert selected.status_code == 303
        assert selected.headers["location"] == f"/runs/{run_id}"
        unmatched = client.get("/", params={"q": "queued"}, auth=auth)
        assert "No runs match your search." in unmatched.text
        assert '<select name="run_id" required disabled>' in unmatched.text


def test_run_picker_shows_empty_archive(tmp_path: Path) -> None:
    with TestClient(build_trace_viewer(TraceReader(tmp_path), "password")) as client:
        page = client.get("/", auth=("mixhound", "password"))
        assert "No runs recorded yet." in page.text
        assert '<select name="run_id" required disabled>' in page.text
        assert "<button disabled>Open run</button>" in page.text
