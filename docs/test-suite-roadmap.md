# Test Suite Review and Repair Roadmap

## Baseline

Review run: `uv run --extra cpu pytest --continue-on-collection-errors`

Observed result: **31 failed, 79 passed, 38 errors**. Twenty-one test modules fail during collection. The test suite is out of sync with several source refactors, and there are also source defects and outdated test doubles.

The working tree already had local changes during review:

- `src/rl_lib/config/new.yaml`
- `src/rl_lib/training/metrics/update/policy.py`

Preserve these while making any repairs. In particular, `test_run_config.py::test_sample_yaml_loads_full_current_run_defaults` checks the sample YAML verbatim.

## Phase 1 — Bring imports and tests in line with refactors

Update stale imports where the test still covers current behavior:

| Stale test import/API | Current location or direction |
|---|---|
| `rl_lib.agent.Agent` | `rl_lib.policy.policy.Policy` |
| `rl_lib.envs.settings.settings` | `rl_lib.envs.settings.wrappers.*` and `rl_lib.envs.settings.env` |
| `rl_lib.tracking.callbacks.record_statistics.RecordStatisticLoggerCallback` | `rl_lib.tracking.callbacks.episode_statistics.EpisodeStatisticLoggerCallback` |
| `rl_lib.tracking.callbacks.factory` | `rl_lib.tracking.callbacks.registry` |
| `rl_lib.tracking.sinks.local_artifact_sink.LocalArtifactLogger` | Current sink API in `local_sink.py` / `async_artifacts.py` |
| `rl_lib.tracking.mlflow_logger` | Current implementation in `rl_lib.tracking.sinks.mlflow_sink` |
| `rl_lib.run_config.RolloutSettings` | `rl_lib.buffers.settings.rollout.RolloutSettings` |
| `rl_lib.training.settings.TrainerSettings` | Current PPO trainer settings under `rl_lib.training.ppo.config` |
| `rl_lib.run_config.AgentSettings` | Rework against current `RunConfig` and policy APIs |
| `VerbosityMetricsLogger` | `VerbosityMetricsSink` |
| `rl_lib.networks.factory.Network` | Rewrite around the current `Policy` / `ActorCritic` composition |
| `inference._episode_stat_from_info` | Current evaluation runtime/statistics helpers |
| `inference.log_evaluation_results` | `evaluation.utils` summary helpers |

Prioritize these affected test areas: benchmark representation probe; rollout buffer and collector; run config and wrappers; evaluation/inference/MLflow evaluation; actor and network tests; agent/policy tests; callback factory and callbacks; checkpoint loaders; local artifact logging; verbosity; PPO trainer and trainer factory.

Some of these are not import-only changes. Tests written around the removed monolithic `Network`/`Agent` need to be rewritten to assert the current `Policy` and `ActorCritic` behavior rather than preserving obsolete APIs.

## Phase 2 — Update test doubles to current interfaces

- [x] **`test_model_checkpoint_callback.py`:** `_RecordingLogger` is abstract because it lacks `log_artifact`, `log_config`, `log_evaluation`, and `log_parameters`. Implement minimal stubs and keep assertions focused on checkpoint behavior.
- [x] **`test_async_artifacts_sink.py`:** add `log_table` to the fake MLflow client because `MLflowMetricsSink.log_evaluation` now calls it.
- [x] **`test_make_env.py`:** `make_env` always applies `NumpyToTorch`, which requires a Gymnasium `VectorEnv`; the tests currently return plain `object()` sentinels. Patch the conversion wrapper or provide an appropriate fake vector environment.
- [x] **`test_train_lifecycle.py`:** extend its fake config with the tracking fields now read by `run_training`, including `run_name` and `experiment_name`.
- [x] **`test_utils_and_tracking.py`:** its MLflow fixture imports the removed `rl_lib.tracking.mlflow_logger`; retarget the fixture to the current sink/builder boundary before diagnosing the remaining logger assertions.

## Phase 3 — Confirm intended contracts, then update tests or source

- [ ] **Artifact path formatting:** `STEP_DIGITS` is 7 in `src/rl_lib/tracking/artifacts.py`, while tests expect three-digit padding. Confirm the intended width for long runs; if seven is intentional, update expected values and test names/docstrings.
- [ ] **Logging setup signature:** tests call `setup_logging` without the required `logs_filepath` argument or pass arguments in the old order. Update them to the current signature and retain coverage for explicit/environment-derived session IDs, directory creation, queue startup, and fallback behavior.
- [ ] **Autoreset/environment settings:** integration tests pass `skip=1` directly to `EnvironmentSettings`, where it is now rejected. Configure frame skipping through the current wrapper settings, then verify the SAME_STEP autoreset behavior against the intended environment contract.
- [ ] **Tracking lifecycle assertions:** once fixtures import again, check whether failure/close-order expectations still match the current logger lifecycle rather than weakening them to make tests pass.

## Phase 4 — Revalidate and refresh documentation

- [ ] Run focused tests after each phase, then the full suite with the same CPU extra:
  `uv run --extra cpu pytest`
- [ ] Run the benchmark metric inventory and refresh `docs/metrics.md` if emitted metric names changed.
- [ ] Update `AGENTS.md`'s “suite is green” status only after the full suite passes; document any remaining strict xfails accurately.
- [ ] Review the final diff carefully and preserve the pre-existing working-tree changes listed above.

## Suggested order

1. Import migrations, then the structural test rewrites.
2. Test-double updates.
3. Contract decisions and test changes.
4. Full-suite run and documentation refresh.
