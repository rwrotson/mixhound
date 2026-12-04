import json
import sqlite3
from html import escape
from itertools import islice
from secrets import compare_digest
from typing import Annotated
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from mixhound.api.health import live
from mixhound.infrastructure.storage.trace_reader import TraceReader, archive_error


def _page(title: str, content: str) -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>{escape(title)}</title><style>
        body{{font:16px system-ui;max-width:75rem;margin:2rem auto;padding:0 1rem}}
        input,select,button{{font:inherit}} li,details{{margin:.5rem 0}} summary{{cursor:pointer}}
        select{{max-width:100%}} form + form{{margin-top:1rem}}
        pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#eee;padding:1rem}}
        </style><h1>{escape(title)}</h1>{content}</html>""",
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _json(data: object) -> str:
    return escape(json.dumps(data, ensure_ascii=False, indent=2))


def _form(query: str, placeholder: str) -> str:
    return (
        "<form><label>Filter "
        f'<input name="q" value="{escape(query)}" placeholder="{placeholder}"></label> '
        "<button>Search</button></form>"
    )


_PAGE_SIZE = 50


def _index_page(runs: list[dict[str, object]], q: str) -> HTMLResponse:
    options = []
    for run in runs:
        label = " · ".join(
            str(run.get(key) or "") for key in ("id", "status", "model", "release", "started")
        )
        if q.casefold() in label.casefold():
            options.append(f'<option value="{escape(str(run["id"]))}">{escape(label)}</option>')
    if options:
        placeholder = "Select a run"
    elif runs:
        placeholder = "No runs match your search."
    else:
        placeholder = "No runs recorded yet."
    disabled = "" if options else " disabled"
    picker = (
        f'<form action="/runs"><label>Run <select name="run_id" required{disabled}>'
        f'<option value="" selected disabled>{placeholder}</option>'
        f"{''.join(options)}</select></label> <button{disabled}>Open run</button></form>"
    )
    return _page("Mixhound runs", _form(q, "Run, status, model or revision") + picker)


def _tree(operations: list[dict[str, object]]) -> str:
    if not operations:
        return ""
    depths: dict[object, int] = {}
    nodes = []
    for node in operations:
        depth = depths.get(node["parent"], -1) + 1
        depths[node["id"]] = depth
        params = escape(urlencode({"q": node["id"]}))
        nodes.append(f'<li><a href="?{params}">{"· " * depth}{escape(str(node["label"]))}</a></li>')
    return f"<details><summary>Operation tree</summary><ol>{''.join(nodes)}</ol></details>"


def _detail_page(
    run_id: UUID, run: dict[str, object], rows: list[dict[str, object]], q: str, tree: str
) -> HTMLResponse:
    summary = f'<p><a href="/">All runs</a></p><pre>{_json(run)}</pre>'
    items = []
    for item in rows[:_PAGE_SIZE]:
        payload = item["data"]
        label = f"{item['seq']} · {item['timestamp']} · {item['kind']}"
        if isinstance(payload, dict):
            label += " · " + str(
                payload.get("name")
                or payload.get("label")
                or payload.get("tool")
                or payload.get("status")
                or ""
            )
        parent = (
            f'<a href="?{urlencode({"q": item["parent"]})}">Parent operation</a>'
            if item["parent"]
            else ""
        )
        items.append(
            f"<details><summary>{escape(label)}</summary>{parent}<pre>{_json(item)}</pre></details>"
        )
    if len(rows) > _PAGE_SIZE:
        params = escape(urlencode({"after": rows[_PAGE_SIZE - 1]["seq"], "q": q}))
        items.append(f'<p><a href="?{params}">Next 50 events</a></p>')
    return _page(
        str(run_id), summary + tree + _form(q, "Stage, operation or candidate") + "".join(items)
    )


def _open_run(run_id: UUID) -> RedirectResponse:
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


def build_trace_viewer(reader: TraceReader, password: str) -> FastAPI:
    """Serve the locally archived run contents to authenticated operators."""
    basic = HTTPBasic()

    def authenticate(credentials: Annotated[HTTPBasicCredentials, Depends(basic)]) -> None:
        if credentials.username != "mixhound" or not compare_digest(
            credentials.password.encode(), password.encode()
        ):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_api_route("/live", live, methods=["GET"])

    archive = APIRouter(dependencies=[Depends(authenticate)])
    archive.add_api_route("/runs", _open_run, methods=["GET"], response_class=RedirectResponse)

    @archive.get("/", response_class=HTMLResponse)
    def index(q: Annotated[str, Query(max_length=256)] = "") -> HTMLResponse:
        try:
            runs = reader.runs()
        except sqlite3.Error as error:
            raise HTTPException(503, archive_error(error)) from error
        return _index_page(runs, q)

    @archive.get("/runs/{run_id}", response_class=HTMLResponse)
    def detail(
        run_id: UUID,
        q: Annotated[str, Query(max_length=256)] = "",
        after: Annotated[int, Query(ge=0)] = 0,
    ) -> HTMLResponse:
        try:
            run = reader.run(run_id)
            if run is None:
                raise HTTPException(404, "Unknown run")
            operations = reader.operations(run_id)
            rows = list(
                islice(
                    (
                        item
                        for item in reader.events(run_id, after=after)
                        if not q or q.casefold() in json.dumps(item, ensure_ascii=False).casefold()
                    ),
                    _PAGE_SIZE + 1,
                )
            )
        except sqlite3.Error as error:
            raise HTTPException(503, archive_error(error)) from error
        return _detail_page(run_id, run, rows, q, _tree(operations))

    app.include_router(archive)
    return app
