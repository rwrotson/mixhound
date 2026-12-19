# Changelog

All notable changes to this project will be documented in this file.

## v0.2.1 (2026-12-19)

### Fix

- **logs**: redact key parameters and percent-encoded secrets

## v0.2.0 (2026-12-19)

### BREAKING CHANGE

- the MIXHOUND_DEADWAX__* settings are now MIXHOUND_UYEDIG__*.
- discovery runs through the orchestrator; `mode` and `parallel_strategies` are gone from the API.

### Feat

- **discovery**: scope repeat history and add the Investigation API
- **discovery**: integrate release tracklists and work performances
- persist exploration and verify Deep discovery candidates
- add experimental Deep discovery retrieval
- **dev**: install Deadwax from the local checkout HEAD
- **discovery**: audit sonic excerpts for verified results
- **discovery**: expose candidate diagnostics and gate comments on ratings
- **discovery**: reserve research slots for catalog recordings
- **discovery**: verify candidate identity and audio before trimming
- **observability**: export discovery traces to local Langfuse
- **observability**: archive discovery traces and browse runs
- **discovery**: combine model, graph, and audio similarity scores
- **progress**: report live tool and verification counts
- **investigations**: reuse research stages and support explicit refresh
- **investigations**: persist evidence graphs and recover published discoveries
- **investigations**: add investigation API and session association
- **discovery**: expose run graph tools to the orchestrator
- **discovery**: rank candidates with a run evidence graph
- **discovery**: remove pipeline mode and use the orchestrator for all runs
- **catalog**: upgrade deadwax and expose structured catalog evidence
- lower research request limits and hint that the research may finish once candidates are plentiful and varied
- resolve missing listening links through Odesli before asking the helper model
- condense long pages into verified quotes with the helper model
- shorten fetched pages to paragraphs and tracklists naming the focus artists
- reject excluded and repeated candidates in record_candidate instead of listing them in the prompt
- build research answers from candidate notes and verify notes by number
- compact old tool results in agent history and cache fetched pages per run
- log per-request token usage and per-tool result sizes

### Fix

- give the trace viewer its own liveness probe
- **cache**: honor tool cache expiry between runs
- **storage**: skip unreadable run files during reconciliation
- fail closed when discovery salvage screening fails
- settle queued and finalizing runs on shutdown
- make session updates atomic
- **discovery**: verify cover attribution independently of recording identity

### Refactor

- replace deadwax with uyedig 0.10.0
- shorten research instructions and move candidate field rules into the schema

### Perf

- **runs**: reuse prior runs and replay feedback once

## v0.1.1 (2026-11-21)

### Fix

- cap model output tokens and keep interim candidates on any research failure

## v0.1.0 (2026-11-20)

### Feat

- add SearXNG web search with Brave fallback and cached results
- add pydantic-evals discovery evals with span-based tool checks and mode comparison
- add session and run services, run queue lifecycle and /api/v1 routes with SSE
- add agentic mode with orchestrator agent, strategy delegation and shared finalize
- add research agents, tools and pipeline-mode research on pydantic-ai
- add LLM model factory and vendored Claude Code adapter on claude-agent-sdk
- port seeding, catalog and page verification, and preview audio matching onto deadwax and librosa
- add infrastructure adapters for deadwax catalog, safe page fetching, cache, search, storage and queue
- port discovery models, evidence rules, context builder and skills from mixtable

### Refactor

- package agent skills inside mixhound so the wheel is self-contained
