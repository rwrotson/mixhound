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

### Stage 5 handoff (2026-11-25)

#### Matched evaluation

| Variant | Mixhound SHA | Deadwax SHA |
| --- | --- | --- |
| Baseline | `fa40d1f63bb1e2e9b0822e28d55f7d164b62fce1` | `2cea710298da1a49c8f3f88efedc7e5d4e1c361a` |
| Deep before the catalog transitions | `2c3f8e0f9d1213381d68f243f59de6a5be0e7d93` | `2cea710298da1a49c8f3f88efedc7e5d4e1c361a` |
| Integrated Deep | `4377ffb4e4e3738c02a2da17351a237ab3579dc1` | `6c54cf555ce5f05fca06047887f39899659727af` |
| Integrated Deep with free web disabled | `4377ffb4e4e3738c02a2da17351a237ab3579dc1` | `6c54cf555ce5f05fca06047887f39899659727af` |

The baseline is the Git parent of `51f17f6`, which introduced experimental Deep. It runs the
original `deep` budget profile on the legacy orchestrator. The archived motivating run's
timestamp falls before that baseline commit. Its exact deployed build is unconfirmed, and its
results are excluded from the matrix. The Deadwax SHAs are the resolved pins in the historical
lockfiles. The free web treatment removes `free_web` from the first-pass schedule in an
isolated copy of the integration commit. Guided routes retain their original allocations and
web tools. The normal guided extension can use unspent search allowance.

The covers fixture uses the archived run's Russian instructions, all nine weighted references,
its target of 16 and its cap of two recordings per artist. Each case starts a fresh investigation
with empty feedback, then uses the same inputs and the saved exploration and graph for two
follow-ups. Each variant uses `openrouter:z-ai/glm-5.3-flash` for both models and the configured
fallback. Primary effort is high and helper effort is low. The primary matrix allows 48 runs
at 30 minutes and $2 each. The initial OpenRouter key allocation remaining was $2.0475. The
45-minute and $3 sensitivity run is outside this matrix.

Artifacts and the revision manifest are in `data/stage5/`. Archived code and environments
are in `envs/`. Each `runs/<variant>/<case>/` holds its session, terminal runs, diagnostics,
research checkpoints, graph and trace. The runner resumes at the next slot using saved
investigation history. The [eval README](../evals/README.md) describes blind review and scoring.

#### Publication checks

An offline check of the exact covers prompt on `4377ffb` detected the cover requirement and
60–90 BPM. It did not detect female lead vocals, electronic arrangement, the reference
composition exclusion, Deek, Anika, HTRK covers, male vocals, pop covers, or the requirement
that the original song be known. This is a gap in deterministic enforcement on the archived
Russian request. Independent review must still record pass, fail or missing evidence for
each condition on each publication.

A cover relevance pass requires the exact recording to fit the brief and satisfy its mandatory
conditions. A source or audio excerpt must refer to that version. Judge the original's
recognizability using evidence about the original recording or composition. Use the mood,
dub production, sparsity and preferred decade for musical fit. A lead with evidence missing
on a required condition remains unconfirmed. Judge the other cases using their own briefs
and use the same review criteria for all variants.

#### Measurements

| Case | Variant | Search | Status | Verified | Leads | Wall time | Input tokens | Cached input tokens | Output tokens | Estimated cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| covers | Baseline | Initial | Partial, `process_failure` | 0/16 | 17 | 1,044.24 s | 546,943 | 599,586 | 101,271 | $0.1508 |
| covers | Deep before the catalog transitions | Initial | Partial, `limit_reached` | 0/16 | 5 | 1,435.31 s | 360,388 | 1,012,992 | 69,284 | $0.1190 |
| covers | Integrated Deep | Initial | Partial, `process_failure` | 0/16 | 18 | 1,800.25 s | 324,030 | 829,184 | 101,415 | $0.1242 |
| covers | Integrated Deep with free web disabled | Initial | Partial, `timeout` | 0/16 | 29 | 1,800.14 s | 672,133 | 3,640,163 | 107,237 | $0.2636 |
| covers | Baseline | Follow-up 1 | Complete | 0/16 | 13 | 1,394.40 s | 1,127,904 | 3,556,643 | 141,602 | $0.3467 |
| covers | Deep before the catalog transitions | Follow-up 1 | Partial, `timeout` | 0/16 | 13 | 1,376.97 s | 392,840 | 905,251 | 125,679 | $0.1490 |
| covers | Integrated Deep | Follow-up 1 | Complete | 0/16 | 23 | 1,752.64 s | 510,230 | 1,185,862 | 114,756 | $0.1695 |
| covers | Integrated Deep with free web disabled | Follow-up 1 | Partial, `process_failure` | 0/16 | 23 | 1,475.24 s | 313,755 | 708,306 | 79,329 | $0.1080 |
| covers | Baseline | Follow-up 2 | Partial, `limit_reached` | 2/16 | 7 | 1,062.50 s | 1,111,565 | 4,222,761 | 187,429 | $0.3870 |
| covers | Deep before the catalog transitions | Follow-up 2 | Partial, `timeout` | 0/16 | 5 | 810.76 s | 446,053 | 690,469 | 62,740 | $0.1190 |
| covers | Integrated Deep | Follow-up 2 | OpenRouter HTTP 402 | 0/16 | 0 | 287.40 s | 83,313 | 54,272 | 18,264 | $0.0233 |

The baseline initial search is stored as `d088029f-157a-4c5c-9109-72ad65c51712`.
The log shows an invalid JSON response during research. The run saved its interim leads.
The pre-integration initial search is stored as `a93cc832-3441-487f-8dc6-b3a44317ff52`.
Integrated Deep stopped at the 30-minute deadline and is stored as
`1f00c80c-b297-4546-a05e-9d5e09db9772`.
The free web ablation is stored as `9de48c97-7de1-42fc-9a02-297eee75d878`.
Baseline follow-up 1 is stored as `f5bedb61-c9eb-4712-be03-acc9f478ad4a` in the initial
search investigation.
Pre-integration follow-up 1 is stored as `4b8c6491-917e-41a2-8a41-645441d6f9b1`.
Integrated follow-up 1 is stored as `cc6df0b4-6e09-4e51-826c-620ebb3ff769`.
No-free-web follow-up 1 is stored as `3ac7c436-ef1d-4eb0-9d4a-99953e7f88cb`.
Baseline follow-up 2 is stored as `bdfd99eb-578c-47c4-acc8-16ae701e993d`.
Pre-integration follow-up 2 is stored as `85ecc7da-ed70-4b58-9085-dffdf83d7612`.
Integrated follow-up 2 is stored as `c6c8c79b-db4d-4092-929b-05bbb7731e96`.
It produced 29 leads, double the estimated model cost of integrated Deep, and no verified
publications. Integrated Deep's free web route admitted two new recordings from two source
URLs. Verification demoted one for missing BPM evidence and the other for missing
independent cover attribution. Catalog tracklist verification accounted for 16 timeouts.

Each initial search had zero published results, zero new relevant published recordings or
artists, and precision@10 of 0. The four initial results contain 69 leads and 56 distinct
recordings in the blind pool. The blind initial lead review found 11 contradictions and
45 unconfirmed items, with zero confirmed relevant items. The detailed verdicts and evidence
are in `first-wave-pool.json` and `grades-first-wave.json`. Preview BPM passed for two
recordings and failed for two. The remaining 52 lacked reliable BPM evidence in the review.

| Initial covers variant | Contradicted leads | Unconfirmed leads | Repeat artist credits | Repeat known albums | Leading discovery domains by lead |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 3 | 14 | 1 | 11 | Newtone Records 5, God Is In The TV 5 |
| Deep before the catalog transitions | 1 | 4 | 0 | 0 | MusicBrainz 2, Merry-Go-Round Magazine 2 |
| Integrated Deep | 1 | 17 | 1 | 0 | Discogs 12, Susanna's Bandcamp 2 |
| Integrated Deep with free web disabled | 6 | 23 | 0 | 0 | Discogs 21, Wikipedia 7 |

One lead can credit multiple discovery domains. Album repeat counts require a known album
name. No source contributed a relevant publication in any of the four initial searches.

The blind pool through the first follow-ups contains 115 recording groups. Two groups for
the same Justine Forever dub were recognized via their exact artist URL and received the
same grade. The frozen follow-up review is in `follow-up-pool.json` and
`grades-follow-up.json`. One recording passed as a lead. Maria Somerville's *Kinky Love*
appeared in integrated Deep via NTS and MusicBrainz. The label confirms the cover, the
recording credits identify Somerville on vocals and Buckley on synthesizer and programming,
and the saved excerpt measured 89.1 BPM. Mixhound demoted it for missing independent cover
attribution. [4AD cover announcement](https://www.youtube.com/watch?v=MfwvCNyipIY)
[Recording credits](https://music.apple.com/us/song/1590914584)

| First follow-up covers variant | Relevant leads | Contradicted leads | Unconfirmed leads | Repeat artist credits within run | Leads with artists already shown | Repeat known albums within run | Leading discovery domains by lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | 0 | 1 | 12 | 2 | 1 | 0 | MusicBrainz 3, Wikipedia 2 |
| Deep before the catalog transitions | 0 | 4 | 9 | 1 | 0 | 0 | NTS 10 |
| Integrated Deep | 1 | 10 | 12 | 0 | 0 | 0 | NTS 17, MusicBrainz 7 |
| Integrated Deep with free web disabled | 0 | 14 | 9 | 4 | 2 | 1 | MusicBrainz 16, psyx Bandcamp 4 |

Each first follow-up had zero published results and precision@10 of 0. No lead with a known
album matched an initial lead's album. In integrated Deep the free web route admitted no
recording on this follow-up.

#### Completed comparisons and quota stop

Eleven of 48 slots reached terminal storage. The second follow-ups of baseline and both
Deep variants with free web hit OpenRouter HTTP 402. Integrated Deep received ten HTTP 402s
in its final run and saved an empty output. The queue stopped after that run saved, with
$0.0288 shown on the key. The no-free-web second follow-up and all 36 slots for `psych`,
`noch`, and `slowcore-strict` remain unstarted. The key allocation observed at start and
stop decreased by $2.0187. The application estimated $1.9601 across the 11 runs. The 45-minute
and $3 setting was skipped.

| Covers variant | Runs | Verified results across runs | Leads | Confirmed new relevant published recordings | New relevant published artists | Total wall time | Input tokens | Cached input tokens | Output tokens | Estimated cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3 | 2 | 37 | 0 | 0 | 3,501.14 s | 2,786,412 | 8,378,990 | 430,302 | $0.8845 |
| Deep before the catalog transitions | 3 | 0 | 23 | 0 | 0 | 3,623.04 s | 1,199,281 | 2,608,712 | 257,703 | $0.3870 |
| Integrated Deep | 3 | 0 | 41 | 0 | 0 | 3,840.29 s | 917,573 | 2,069,318 | 234,435 | $0.3170 |
| Integrated Deep with free web disabled | 2 | 0 | 52 | 0 | 0 | 3,275.38 s | 985,888 | 4,348,469 | 186,566 | $0.3716 |

The pooled review has 122 recording groups with 1 pass, 37 failures, and 84 unconfirmed.
Three groups linked to the same Justine Forever dub received the same verdict. The pool
and frozen evidence notes are in `pool.json` and `grades.json`. Per-run scores are in
`scores.json`. The review used one evaluator and retained missing verdicts where the
sources or previews were insufficient. Recording and release identities depend on
available catalog identifiers and credited names.

The baseline's only two publications were on its second follow-up. They share no artist
or album with each other or with earlier baseline leads. The new relevant publication and
artist counts stay at zero. Confirmed precision@10 is 0 for every saved run. The baseline's
second follow-up has one unconfirmed result in its top ten, giving a possible precision@10
of 0.10. Chromatics' *Running Up That Hill* failed the tempo requirement at 103.36 BPM.
Flunk's *Blue Monday* lacks tempo evidence tied to the exact *For Sleepyheads Only* version.
[KEXP track entry](https://www.kexp.org/playlist/2026/5/21/3pm/)
[Beatservice release](https://www.beatservice.no/release.asp?catno=51)

| Mandatory covers condition | Pool pass | Pool fail | Pool missing | Flunk | Chromatics |
| --- | ---: | ---: | ---: | --- | --- |
| Exact version | 65 | 0 | 57 | Pass | Pass |
| Documented cover by a different performer | 62 | 9 | 51 | Pass | Pass |
| Known original song | 22 | 0 | 100 | Pass | Pass |
| Female lead vocals | 17 | 7 | 98 | Pass | Pass |
| 60–90 BPM | 6 | 3 | 113 | Missing | Fail |
| Electronic arrangement | 12 | 1 | 109 | Pass | Pass |
| Different composition from the references | 61 | 19 | 42 | Pass | Pass |
| Exclude reference artists | 60 | 1 | 61 | Pass | Pass |
| Exclude Deek releases | 43 | 6 | 73 | Pass | Missing |
| Exclude Anika | 60 | 0 | 62 | Pass | Pass |
| Exclude HTRK covers | 60 | 0 | 62 | Pass | Pass |
| Exclude male vocals | 9 | 5 | 108 | Missing | Missing |
| Exclude pop-style covers | 6 | 2 | 114 | Missing | Missing |

The baseline met the cap of two publications per artist on its second follow-up. The cap
remains unconfirmed on the other saved runs because their publication lists are empty.

In the second follow-ups, baseline repeated one artist credit and one known release within
its seven leads. Two of those leads had an artist shown earlier. Deep before integration
repeated no artist or release within its five leads. One lead had an artist shown earlier
and one had an earlier known release. It also found *Kinky Love*, via its tracklist route
and MusicBrainz, and demoted it for the same cover-attribution gap. No discovery source
contributed a confirmed relevant publication. The only confirmed relevant recording was
an unpublished lead in both Deep variants that ran with free web.

#### Rollout decision

**Keep Deep opt-in.** Baseline and integrated Deep each produced zero confirmed new relevant
cover publications, so the percentage gain from baseline is undefined and the 50% target is
unconfirmed. The published follow-ups yielded zero confirmed new relevant artists.
The other cases remain unmeasured. The ablation lacks its last follow-up and the last
integrated Deep run was credit-limited. The Russian prompt's uncovered requirements and
the tempo violation in a baseline publication show that mandatory publication controls
also need verification before a default rollout.

`uv run poe check` passed in Mixhound (868 offline tests, 95.48% branch-enabled coverage)
and Deadwax (1,306 offline tests, 96.99%). Both passed Ruff, mypy and their import contracts.
Mixhound also passed the full check with local Deadwax HEAD installed. The tests cover
resuming an investigation with its existing run history and keeping discovery provenance out
of the blind review export. The separate Deadwax live suite and documentation build were
outside this evaluation. Deadwax source and docs were unchanged.
