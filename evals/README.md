# Discovery evals

Opt-in evaluation of discovery runs on fixed reference sets with real models, built on
[pydantic-evals](https://ai.pydantic.dev/evals/). The runs spend subscription quota or API credit and
reach the network (deadwax, Brave, the LLM), so they are not part of `poe check`. The offline tests in
`tests/unit/evals/` do run in `poe check`; they keep the harness working.

```bash
uv sync --all-groups                                     # the `evals` group: pydantic-evals, opentelemetry-sdk
uv run poe evals run --case slowcore-strict --depth quick --out reports/baseline
uv run poe evals run --model claude-code:opus --judge
uv run poe evals compare reports/baseline/pipeline.json reports/next/agentic.json
```

`run` researches each case with the discovery orchestrator and prints a report. Settings come
from `.env` like the server's. Evals use in-memory storage, and every case starts with no history.
`--model --helper-model --depth --minutes --max-usd --effort --count` override the case
settings. `--repeat` and `--concurrency` (default 1, because MusicBrainz allows one request per second)
control the runs. `--out` saves an `agentic.json` report with each case's run and diagnostic.
`compare` accepts any two saved reports, including earlier pipeline reports.

Cases live in `datasets/discovery.yaml`. They were converted from mixtable's
`server/tools/discovery_eval_fixtures.json`, with local references turned into manual ones.

## Metrics (from each run, V1 `summarize`)

verified, leads, verified_share, distinct_artist_share, mean_similarity, mean_audio_similarity,
seconds, research_seconds, cost_usd, input/cached/output tokens, web_searches,
research_searches, candidates, sonic_evidence_share, overlap. Attributes: status, failure, partial,
tracks (`✓` verified, `·` lead, with research/audio similarity), strategies, rejections.

`sonic_excerpt_verified_tracks` and `sonic_excerpt_matched_tracks` compare published verified
tracks with those that have a quote found in the relevant recording context. The saved
`sonic_excerpts` diagnostic includes claims, quotes, source URLs and skip reasons. Use it to
judge whether the quotes support the claims when reviewing `slowcore-strict` and `noch`.

## Evaluators

| Evaluator | Result |
|---|---|
| `RunCompleted` | assertion: the run completed; the reason gives the failure code, detail and partial flag |
| `VerifiedCount` | `verified_share` of `desired_count`; `any_verified` |
| `ExclusionsRespected` | assertions over shown tracks: excluded and reference artists, reference recordings, year range, per-artist cap |
| `KnownReferenceIds` | assertion: answers and tracks cite only the run's reference IDs |
| `Novelty` | `distinct_artist_share`, `new_artist_share` (artists not among the references) |
| `GroundedUrls` | `grounded_url_share`: the share of answer URLs that a tool returned or the agent opened |
| `CatalogCheckedBeforeAnswer` | `catalog_checked`, `checked_share` of answered candidates passed to `verify_candidates` |
| `ToolUsage` | `tool_calls` and `calls_<tool>` counts |
| `InstructionFit` (`--judge`) | the helper model's `instruction_fit` score and pass |

The span-based evaluators read the agents' tool calls from OpenTelemetry spans that are recorded in
memory (`tracing.enable()`); nothing is exported. Without spans, these evaluators return no result.

## Investigations and blind review

The [`covers` case](datasets/discovery.yaml#L247) defines the prompt and nine weighted
references. Its target is 16 verified recordings.

Run the same investigation with the server's history, graph and research repositories in an
isolated output directory. This runner sets 30 minutes and $2 per run and uses the models
configured in the supplied environment file. It submits the case once and then submits two
follow-ups with the same references and instructions. Run it again with the same output
directory to continue from the saved runs. Use `--through 1` or `--through 2` to stop after a
specific run.

```bash
uv run --no-sync python -m evals.investigation --dataset evals/datasets/discovery.yaml \
  --case covers --env-file .env --out data/stage5/runs/integrated/covers
```

Historical comparisons require private local inputs such as archived Mixhound trees and any
saved runs you want to reuse. To regenerate historical runs, copy `investigation.py` into
`evals/` in each archived Mixhound tree.
Sync each environment with `uv sync --locked --group evals`, run its Python from that tree,
and pass the same dataset and environment file by absolute path. Give each variant and case
a separate output directory. Record both source SHAs and any treatment applied to the tree.

The example commands use the Git-ignored `data/stage5/` directory. They generate run
artifacts under `runs/` and write `pool.json` and `scores.json`. Create `grades.json` during
the blind review and pass it as input to scoring.

Export a pooled review file before reading the results by variant. It merges recording identities
within each case and omits variant, rank, publication status, model scores and discovery paths.
Grade against the case brief with recording-specific evidence. Use `pass`, `fail`, or `missing`
for relevance and the named conditions in `evals/pooled.py`. Key each grade by the anonymous
recording ID and attach evidence in `notes`. Include both published recordings and leads in the
review. Publication and novelty metrics use the ranked published results.

```bash
uv run --no-sync python -m evals.pooled data/stage5/runs data/stage5/pool.json
uv run --no-sync python -m evals.pooled data/stage5/runs data/stage5/scores.json \
  --grades data/stage5/grades.json
```

Precision divides confirmed relevant results among the first ten slots by ten. The score also
reports how many of those slots contain a recording with missing relevance evidence. Novelty is
relative to the earlier published results in the same investigation. Source counts credit
discovery domains with recorded provenance and show sole-source counts separately. Release repeat
counts use normalized album titles and require a known album.
