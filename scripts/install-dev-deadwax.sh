#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
deadwax_source=${DEADWAX_SOURCE:-"$project_dir/../deadwax"}

if ! checkout=$(git -C "$deadwax_source" rev-parse --show-toplevel) ||
    ! revision=$(git -C "$checkout" rev-parse --verify HEAD) ||
    ! git -C "$checkout" cat-file -e "$revision:src/deadwax/__init__.py"; then
    printf 'DEADWAX_SOURCE=%s must point to a Deadwax checkout with a commit.\n' "$deadwax_source" >&2
    exit 1
fi

# Match the environment used by uv run, including an explicit environment override.
cd -- "$project_dir"
environment=${UV_PROJECT_ENVIRONMENT:-.venv}
python="$environment/bin/python"
uv sync --locked --all-groups --no-install-package deadwax
source_uri=$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$checkout")
uv pip install --python "$python" "deadwax @ git+${source_uri}@${revision}"
printf 'Development Deadwax is pinned to %s. Run Poe with uv run --no-sync poe -e simple.\n' "$revision"
