# mixhound

Crate-digging agent: finds recordings similar to weighted references, verifies them against catalogs, and returns playable sources.

## Development

Use the adjacent `../deadwax` checkout or set `DEADWAX_SOURCE` to another local checkout.
The script installs that checkout's current commit into the Mixhound environment.

```bash
./scripts/install-dev-deadwax.sh
uv run --no-sync pre-commit install
uv run --no-sync poe -e simple serve  # http://127.0.0.1:8000/docs
uv run --no-sync poe -e simple check
```

Configuration is read from `MIXHOUND_*` environment variables and `.env`; see `.env.example`.

Rerun the script after committing changes in Deadwax. Use `uv run --no-sync`
and Poe's `-e simple` so the development environment keeps that commit. Running
`uv sync --locked --all-groups` restores the release dependency. If you reinstall
Mixtable's launch agent with `MIXHOUND_SOURCE`, run this script after the installer
and restart the service.

Docker and CI use the Deadwax tag in `pyproject.toml` and `uv.lock`. Update the
release pin when cutting a Mixhound release that needs a newer Deadwax tag.

## Docker

```bash
docker compose up --build
```

## Web search

Research needs a web search: a Brave Search API key (`MIXHOUND_SEARCH__BRAVE_API_KEY`), a SearXNG instance, or both (Brave first, SearXNG when it fails). A local SearXNG with JSON output and Google disabled:

```bash
docker compose --profile search up -d searxng
echo 'MIXHOUND_SEARCH__SEARXNG_URL=http://localhost:8888' >> .env
```

SearXNG sends queries to its upstream engines from your IP and spaces them using `MIXHOUND_SEARCH__SEARXNG_MIN_INTERVAL`.

## Discovery API

Create and read investigations at `/api/v1/discovery/investigations`.
An investigation holds a named chain of runs, references and feedback. A new
investigation can share an existing graph and saved research by passing its
`research_context_id`. Set `refresh` on a run to redo its research and fetch
fresh answers from the sources it visits.

Queue a run on `/api/v1/discovery/investigations/{investigation_id}/runs`.
The default `settings.repeat_scope` of `project` checks earlier proposals from
the investigation IDs supplied in `project_investigation_ids`. The current
investigation always counts. Use `investigation` for its history alone.
Clients can check for support at `/api/v1/discovery/capabilities`.

## Run observability

File-backed discovery records a local trace in `data/observability/runs.sqlite3`.
It contains model inputs and outputs, tool calls, stage timings, and evidence used
to accept or reject candidates. Keep the archive and any exports private. Known
provider credentials and sensitive fields are redacted before persistence, and
affected events carry a `redacted` flag. A run can succeed with an incomplete
archive. Gaps in event sequence and the archive index show missing observations.

```bash
uv run mixhound-trace list --status failed
uv run mixhound-trace show RUN_ID --match candidate.score
uv run mixhound-trace compare FIRST_RUN_ID SECOND_RUN_ID
uv run mixhound-trace export RUN_ID > run.jsonl
uv run mixhound-trace pin RUN_ID
uv run mixhound-trace unpin RUN_ID
```

Set `MIXHOUND_OBSERVABILITY__VIEWER_TOKEN` in `.env` for the read-only local
browser interface. Open `http://127.0.0.1:8010` and sign in as `mixhound` with
that password. The Compose service mounts the existing data volume read-only.

```bash
docker compose --profile observability up --build mixhound trace-viewer
```

For runs stored directly on your machine, start the viewer with
`uv run uvicorn mixhound.main:create_trace_viewer --factory --host 127.0.0.1 --port 8010`.
For Docker runs, use `docker compose exec mixhound mixhound-trace list` or execute
other CLI commands in the same container.

Completed archive records expire after 90 days unless pinned. The worker prunes
expired records on startup and after a run finishes. A compressed event budget
of 128 MiB per run bounds storage. Set
`MIXHOUND_OBSERVABILITY__RELEASE` to the build revision for reliable comparisons
across releases. Optionally set `MIXHOUND_OBSERVABILITY__OTLP_ENDPOINT` to a
collector's full HTTP URL, for example `http://localhost:4318/v1/traces`.
This collector receives timings, operation types, correlation IDs, and outcome
codes. Older runs retain their available summary.

### Local Langfuse

The separate Langfuse 4.84.0 stack serves the UI on `http://127.0.0.1:3000`.
Its databases and object storage use Docker volumes. Usage telemetry is disabled.

From the repository root, generate a private `deploy/langfuse/.env` once and keep
it across restarts. The example lists the required secrets.

```bash
(
  set -eC
  umask 077
  while IFS='=' read -r key _; do
    value=$(openssl rand -hex 32)
    printf '%s=%s\n' "$key" "$value"
  done < deploy/langfuse/.env.example > deploy/langfuse/.env
)
```

```bash
docker compose --env-file deploy/langfuse/.env -f compose.langfuse.yml up -d --wait
curl -fsS http://127.0.0.1:3000/api/public/ready
```

Open the UI and sign up. Create an organization and a project named `mixhound`,
then generate a key pair in the project's API key settings. Save the pair in
`deploy/langfuse/.env` as `MIXHOUND_OBSERVABILITY__LANGFUSE_PUBLIC_KEY` and
`MIXHOUND_OBSERVABILITY__LANGFUSE_SECRET_KEY`.

For a worker running on the host, set `MIXHOUND_OBSERVABILITY__LANGFUSE_URL`
to `http://127.0.0.1:3000` and pass both project keys through its private
environment. The three settings are optional as a group. The URL must be a
loopback HTTP(S) origin. File-backed workers with run capture enabled send new
runs to Langfuse. Filter by the `mixhound_run_id` metadata key and open Timeline.
Langfuse receives redacted inputs and outputs with a 16 KiB JSON limit per
field. The SQLite archive retains the full redacted events within its run budget.

Stop the stack with `down`. The next `up` reuses the volumes and project.

```bash
docker compose --env-file deploy/langfuse/.env -f compose.langfuse.yml down
```
