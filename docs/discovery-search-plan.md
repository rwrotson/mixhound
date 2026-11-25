# Discovery search implementation plan

Stages 1–4 are implemented. Each stage is a separate implementation session and commit handoff. At each handoff, record the checks, results, and any remaining work here. Follow the repository and path-specific agent guides.

## Goal and baseline

Find more relevant recordings across more sources on the first run and reach new artists, releases, and scenes on follow-up. Prioritize breadth and depth of retrieval, then improve musical ordering and verification coverage.

The motivating follow-up (`59141ca1-9c65-43cd-8255-7d8d4e64b881`, session `5dc4cd6d-9528-4d01-8b25-73a8422f5dd5`) returned 6 of 16 requested tracks after 251 searches. Several credits and releases clustered around Susanna, and earlier runs repeatedly found The Space Lady. The available local archive has no trace for this run. Its `process_failure` code leaves the exact failure and stage-by-stage candidate losses unknown. Keep the screenshot's observations separate from measured baselines.

The current catalog expansion has eight extra lookups and 20 seconds shared across the run, with at most six positive seeds. Mixhound drops Deadwax's `co_played` relations from its request and omits NTS from its default source selection. The [research notes](discovery-search-research.md) cover the case for multiple retrieval routes, curated tracklists, scoped evidence, and audio features.

## 1. Experimental Deep retrieval in Mixhound

- Add an opt-in Deep path. Divide initial search across four routes: radio shows and compilations, labels and collaborators, combinations of sonic traits, and free web exploration. For cover requests, let the trait route start from themed collections and performances of other compositions. Give each route a starting allocation. After one pass, shift unused capacity toward routes producing new records and sources.
- Give free web exploration a quarter of the search-phase time and model budget. Allow it to choose queries, languages, domains, and new directions based on artist names, curators, shows, and scenes found on opened pages. Ingest concrete recordings and next steps as they arrive. Keep source URLs and supporting excerpts and verify the recording mention before using a page as discovery evidence. Use snippets to navigate to pages.
- Add a Deep catalog exploration profile using the current API. Enable NTS for this profile, request `broadcast`, `mix`, `co_played`, `compilation`, and `alias` where available, and widen `covered_by` for targeted cover exploration. Record versioned recording identities, discovery route, reference, and provenance in a server-side pool capped at 300 unique recordings. Send the model compact batches. Record per-route requests and new candidates.
- Confirm that two independent routes can produce distinct candidates and that a failed route leaves successful discoveries available. Use the [GABI tracklist](https://www.nts.live/shows/breakfast/episodes/breakfast-gabi-17th-march-2025) as a fixture source for a path from System Olympia or Carla dal Forno to Courtesy's *You're Not Alone*. Keep the [Fango Radio tracklist](https://www.fangoradio.com/shows/161/3150) as a contrasting example of discovery through another scene. Neither fixture requires live requests in unit tests.

### Stage 1 handoff

- Set `depth: deep` to opt in. Free web exploration receives one quarter of the search time, spending cap, and model request allowance, rounded down to whole requests. The three guided routes each get an initial allocation. The extension goes to the guided route with the most new recordings, with new sources breaking ties.
- Deep adds NTS to the configured catalog sources, requests the expanded relations from the pinned Deadwax API, and widens `covered_by` for cover requests. The run-local pool holds up to 300 unique recording identities. Route metrics include model requests, new recordings, new source URLs, and failures. The run trace records provenance and next steps.
- `uv run poe check` passed with 820 offline tests and 95.08% branch-enabled coverage. Ruff, all eight import contracts, and mypy passed. The NTS and Fango Radio fixtures cover distinct route discoveries, a failed route, and rejection of snippet-only evidence.
- Live model and catalog runs were skipped. Measure retrieval quality in stage 5. Persistence across runs and replacement after verification remain stage 2 work.

## 2. Follow-up and candidate verification in Mixhound

- Persist unexpanded leads, visited queries and pages, source provenance, and branch yield at the investigation level. Preserve progress on partial completion. Prioritize unvisited branches and underrepresented references on follow-up. Retain the existing evidence reuse and `refresh` behavior. Read old investigations with an empty exploration queue when it is absent. Preserve cancellation and exercise recovery when saving the same run again.
- Start checking after the first retrieval pass. Check up to `desired_count` candidates per batch and take replacements from the pool when candidates are rejected. Reserve the last quarter of time and budget for verification and publication. Apply the existing identity, evidence, and listening checks throughout. Trace found, unique, checked, rejected, and published counts, with failure reasons, time, and cost by route.
- Derive required, preferred, and excluded traits once per run. For the motivating case require a documented cover by a different performer, female lead vocals, 60–90 BPM, and an electronic arrangement. Enforce exclusions including the compositions already represented by the references, the Deek label, Anika, HTRK covers, male vocals, and pop-style covers. Use the original-song requirement in the request when judging the cover. Verify the exact version, check BPM from scoped evidence or usable audio, and support claims about vocals and arrangement with scoped credits or descriptions. Reject contradictions. Place promising candidates with missing evidence in `unverified_leads` with the missing condition. Rank on dub production, sparsity, mood, preferred era, and similarity to the weighted references.
- Use graph proximity to choose transitions. Order publishable recordings by musical fit and prefer new artists, releases, and compositions among comparably relevant candidates. Keep `No repeat artists` a hard exclusion when set. Apply per-artist limits using confirmed artist identities across solo and collaboration credits. Cover old investigations, repeat artists, version-aware deduplication, unknown BPM, and replacement after rejection with offline tests.

### Stage 2 handoff

- Deep checkpoints directions, visited queries and pages, versioned source provenance, and branch yield under the investigation. Follow-ups prioritize unexpanded directions and less-covered references. Older artifacts load with empty exploration progress, and `refresh` bypasses saved research and exploration.
- Deep verifies batches of up to `desired_count` after the first retrieval pass and draws replacements from the pool. Verification and publication have the final quarter of the run's time and model budget reserved. A verification timeout keeps completed batches and saved exploration progress.
- Publication checks cover attribution, the requested original work, scoped vocal and arrangement evidence, and tempo from a scoped source or a preview with a strong pulse. Leads expose missing requirements in `missing_conditions`, including original-song conditions outside the supported title, performer, and date checks. Ordering uses musical fit and favors distinct artists, releases, and compositions among close scores. Artist limits use confirmed catalog identities and available credits.
- Run metrics and traces report found, unique, checked, rejected, and published counts by route, with reasons, time, and estimated cost. Offline cases cover recovery on a repeated save, cancellation, timeouts, artist overlap, exact versions, missing BPM, and replacement after rejection.
- `uv run poe check` passed with 860 offline tests and 95.45% branch-enabled coverage. Ruff, all eight import contracts, and mypy passed.
- Live model and catalog runs remain for stage 5. The next implementation stage is Deadwax qualification.

## 3. Catalog transitions in Deadwax

- Complete the pending E-3 live qualification before opening a new stage in `../deadwax/DEADWAX_PLAN.md`. Compare the pinned v0.2.0 with current Deadwax, which already contains a fix for resolving unmarked covers from documented performance relations.
- Add bounded, opt-in enumeration of recordings on a specific release through MusicBrainz and Discogs. Preserve track position, exact track credit, available identifiers, and source. Add bounded enumeration of performances by MusicBrainz Work ID, retaining explicit cover attributes and separating work identity from recording versions. Expose missing coverage through the existing source diagnostics. SecondHandSongs may supplement work coverage when allowed by its API terms.
- Verify the adapters and output contracts with fixtures and supported live checks. Run `uv run poe check` and the strict documentation build. Record the Deadwax handoff and leave its release and dependency update for the integration stage.

### Stage 3 qualification handoff (2026-11-25)

E-3 is closed. The Deadwax live suite finishes the first pass, waits 30 seconds if a scenario failed solely because MusicBrainz returned HTTP 503 after HTTP retries, and repeats eligible scenarios once in their original order. The report shows every attempt. A failed retry or an independent first-pass failure fails the suite.

`NO_PROXY=musicbrainz.org uv run poe test-live` passed all 29 scenarios on the first attempt in 338.77 seconds. The six artist and label cases and Genius passed. Simulated runs separately verified the delayed retry, its ordering, and the exit status for recovery, repeated HTTP 503, and other failures.

#### Earlier qualification evidence

- Deadwax `38fbbc2` fixed Nodriver navigation and preserves a confirmed block in the source diagnostic when the final HTML transport fails. Deadwax `4b23533` switched Discogs to API v2 for all lookups and removed release-page user reviews. The separate API inventory is recorded in `DEADWAX_PLAN.md`. Additional API fields were verified on a live response and are outside the implementation of that change.
- On `4b23533`, targeted Discogs live checks passed for release, artist, and label IDs without a token and an album search with a token. `uv run poe check` passed with 1,300 tests and 96.99% branch coverage. The strict documentation build passed.
- The preceding complete live run finished all 29 scenarios in 5 minutes 22 seconds. It passed 26, including all six artist and label scenarios, Genius, and all three MusicBrainz cases that failed in the previous full run. MusicBrainz returned HTTP 503 on `codeine_promise_of_love`, `spiritualized_shine_a_light`, and `jeff_buckley_sky_blue_skin`.
- An earlier standard Deadwax live suite failed in the track corpus. A repeat with `NO_PROXY=musicbrainz.org` passed all six artist and label cases and the first two track cases. It was stopped after three failures: Discogs reviews raised a Nodriver `AttributeError` on `deadbeat_blue_moon`, and MusicBrainz returned HTTP 503 on `open_yellow_circle` and `jason_gibbs_starlings`. The remaining 18 cases did not complete.
- Compared the pinned v0.2.0 (`2cea710`) with Deadwax `9424f37`. All three cover regression cases passed on the current revision and failed on the pin. Live, current SecondHandSongs found sourced cover relations for Johnny Cash's *Hurt* and This Mortal Coil's *Song to the Siren*, which the pinned adapter missed. The original by Nine Inch Nails was rejected as a cover by both. Current MusicBrainz found the This Mortal Coil cover in one run. Intermittent HTTP 503 prevented a matched comparison across the MusicBrainz cases.
- `uv run poe check` passed in Mixhound (860 tests, 95.45% branch-enabled coverage) and Deadwax (1,303 tests, 97.00%). The strict Deadwax documentation build passed. The checks used the existing project environments.

### Stage 3 implementation handoff (2026-11-25)

- Deadwax exposes `release_tracklist()` for exact MusicBrainz and Discogs release IDs and `work_performances()` for MusicBrainz Work IDs. Both are opt-in and return bounded, sourced results with truncation and coverage diagnostics. Release tracks preserve position and credited names. Work results separate work and recording identity and retain explicit cover attributes.
- Deadwax `uv run poe check` passed with 1,306 tests and 96.99% branch-enabled coverage. Ruff, all 16 import contracts, mypy, and the strict documentation build passed.
- Uncached live checks returned the requested first three tracks from each of two *OK Computer* editions and 15 *Song to the Siren* performances, including 11 explicit covers. Deadwax's `DEADWAX_PLAN.md` records the release and work IDs.
- Stage 4 starts with the Deadwax release and the Mixhound dependency and lockfile update.

## 4. Integrate the Deadwax transitions in Mixhound

- Update the pinned Deadwax dependency and lockfile together. Map both transitions into Mixhound's catalog port with source provenance. Schedule `label → compilation → recording` and `recording → work → other performances` using the same budgets, investigation queue, and version-aware deduplication. Keep source failures local to a branch and exercise missing identifiers, partial replies, and supported older snapshots. Run `uv sync --locked --all-groups` and `uv run poe check`.

### Stage 4 handoff (2026-11-25)

- Deadwax v0.3.0 was tagged and pushed at `6c54cf5`. The tagged dependency and lockfile were updated together. Local development uses the current commit of the adjacent Deadwax checkout through `scripts/install-dev-deadwax.sh`.
- Deep enumerates exact release editions and MusicBrainz works within the shared catalog expansion budget. It queues documented compilations and label releases credited to Various Artists. Graph edges retain the source pages, printed track credits and positions, and work performance attributes. The same recording can collect provenance from both paths while distinct versions remain separate.
- Failed and partial catalog branches remain eligible on follow-up. Successful entries from partial replies are imported immediately. Older graph and exploration snapshots load with defaults for the new fields.
- `uv sync --locked --all-groups` and `uv run poe check` passed in Mixhound with 866 offline tests and 95.45% branch-enabled coverage. The development install was verified against the local Deadwax `HEAD`. Deadwax release CI and package builds passed. GitHub Pages deployment failed while resolving the uploaded artifact, including after a retry and a separate run. PyPI publication was skipped by the workflow.
- Live Mixhound evaluation remains stage 5 work.

## 5. Evaluate and decide whether to enable Deep by default

- Add the motivating covers case to the [eval harness](../evals/README.md). Run it and `psych`, `noch`, and `slowcore-strict` as an initial search plus two follow-ups per case. Compare the current baseline, the new Mixhound with existing Deadwax capabilities, and the integrated variant. Include a comparison with free web exploration disabled to estimate its unique contribution. Use the same models, inputs, and **30 minutes / $2** for matched runs. A separate **45 minutes / $3** setting is available for a Deep budget sensitivity check.
- Blindly judge pooled recordings for relevance. Count new relevant recordings and artists, source contributions, repeat artists and releases, results verified out of 16 for the motivating case, and precision at ten. Report pass, fail, and missing evidence per mandatory condition alongside runtime, token usage, and cost.
- The initial rollout target is **50% more new relevant recordings** on the covers case across three runs, with improved new relevant artist coverage on follow-up. Inspect the other cases for regressions and meet all mandatory publication conditions before enabling the new path by default. Run `uv run poe check` in both repositories. Consider a persistent tracklist index and audio embeddings after the results quantify where retrieval and ranking still lose relevant recordings.
