# runs.py

- `RunService` owns queuing, execution, cancellation, recovery, persistence, and status following. Keep discovery stages in `DiscoveryExecutor` and event delivery in `RunEvents`.
- Keep run input and feedback snapshots stable after creation. Preserve the lock around submission, cancellation, shutdown and the start of queued work. Only the storage owner can execute or recover runs.
- Check lifecycle changes in `tests/unit/services/test_runs.py` and HTTP changes in `tests/unit/api/test_runs.py`.
