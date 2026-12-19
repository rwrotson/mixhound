#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
uyedig_source=${UYEDIG_SOURCE:-"$project_dir/../uyedig"}

if ! checkout=$(git -C "$uyedig_source" rev-parse --show-toplevel) ||
    ! revision=$(git -C "$checkout" rev-parse --verify HEAD) ||
    ! git -C "$checkout" cat-file -e "$revision:src/uyedig/__init__.py"; then
    printf 'UYEDIG_SOURCE=%s must point to a Uyedig checkout with a commit.\n' "$uyedig_source" >&2
    exit 1
fi

# Match the environment used by uv run, including an explicit environment override.
cd -- "$project_dir"
environment=${UV_PROJECT_ENVIRONMENT:-.venv}
python="$environment/bin/python"
uv sync --locked --all-groups --no-install-package uyedig
source_uri=$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$checkout")
uv pip install --python "$python" "uyedig @ git+${source_uri}@${revision}"
printf 'Development Uyedig is pinned to %s. Run Poe with uv run --no-sync poe -e simple.\n' "$revision"
