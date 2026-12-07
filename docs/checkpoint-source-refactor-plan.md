# Checkpoint Source Refactor Plan

## Goal

Make evaluation-from-a-training-run independent of where the run was recorded.
The evaluation flow should use the same source interface whether artifacts
come from MLflow or the local filesystem. Switching between those backends
should require selecting a different `CheckpointSource`, not changing policy
construction or inference code.

Keep the existing ad-hoc local entry point that accepts a config file and a
checkpoint file. It serves use cases that do not have a tracked run.

## Current Architecture

The write path already has a backend abstraction: checkpoint callbacks write
through `MetricsSink`, implemented by the MLflow and local sinks. The read path
is split:

- `LocalCheckpointLoader` loads a PyTorch model or state dict from a file.
- `MLflowCheckpointLoader` downloads a periodic state dict or loads an MLflow
  final model.
- `evaluation/mlflow_evaluation.py` separately handles MLflow run discovery,
  configuration download, and evaluation setup.

The loaders share a `load(network, device)` shape, but there is no formal
interface for run discovery, config loading, or selecting the appropriate
checkpoint loader.

The evaluation package is currently mid-refactor and not runnable end-to-end.
In particular, its public exports are commented out, it imports a missing
`evaluation/runtime.py`, and some code refers to fields and functions that are
not present in the current `RunConfig` and inference APIs. This plan first
adds the source abstraction; repairing that evaluation flow is a separate
follow-up.

## Proposed Package

Add `src/rl_lib/checkpoints/` as the read-side counterpart to
`tracking/sinks/`.

### `base.py`

Define the common source and reference abstractions:

- `RunRef`: immutable metadata for one discovered run, including its source
  identifier, display name, experiment, unique selection prefix, and start
  time.
- `CheckpointLoader`: a protocol for loading weights into a configured
  `nn.Module`.
- `CheckpointSource`: an abstract source with methods to discover runs, load a
  run's validated config, and create a loader for the requested checkpoint.
  Provide shared run resolution behavior: discovery, identifier/prefix
  matching, and optional interactive selection.

The shared prefix selection currently implemented for MLflow should move into
this source-agnostic layer.

### `loaders.py`

Move the existing checkpoint-loading implementation here:

- `_load_checkpoint_object`
- `LocalCheckpointLoader`
- `MLflowCheckpointLoader`
- `FINAL_MODEL_ARTIFACT`

Preserve strict state-dict loading, support for serialized modules and wrapped
state-dict mappings, `_orig_mod.` prefix handling, device mapping, and the
existing trusted-file caveat for `weights_only=False`.

Keep `rl_lib.checkpoint_loaders` as a compatibility re-export module so
existing imports continue to work.

### `config_loading.py`

Provide a shared helper for reading stored run configuration YAML and
validating it as `RunConfig`. Move the existing MLflow backward-compatibility
cleanup here, including removal of recorded runtime facts and filtering of
obsolete wrapper options. Both source implementations should use the same
validation path.

### `mlflow.py`

Implement `MLflowCheckpointSource`:

- Discover eligible runs using the MLflow logged-model registry, with the
  existing artifact-directory fallback for older MLflow versions.
- Download and validate `config/run_config.yaml`.
- Return an `MLflowCheckpointLoader` for either a periodic checkpoint or the
  final model.

MLflow-specific client and artifact operations stay inside this implementation.

### `local.py`

Implement `LocalCheckpointSource`, configurable with a logs root:

- Discover runs from the existing
  `logs/<experiment>/<algorithm>/<session>/artifacts` layout.
- Use the stored `config/run_config.yaml` and the shared config loader.
- Return a local loader for the selected checkpoint.

For periodic checkpoints, resolve the padded step filename in the local
artifact layout. For the final checkpoint, prefer `final_state_dict.pt`, with
`final_model.pt` as a compatibility fallback. The exact local run identifier
should include enough path components to avoid collisions between algorithms
or experiments.

Local and MLflow artifact layouts intentionally remain backend details. The
evaluation orchestrator should not construct artifact paths itself.

### `registry.py`

Add a small source registry for CLI/backend selection:

```python
SOURCE_REGISTRY = {
    "mlflow": MLflowCheckpointSource,
    "local": LocalCheckpointSource,
}
```

The registry is a substitution point for entry points; it should not introduce
config-driven backend selection or additional machinery.

## Evaluation Integration (Follow-Up)

Once the evaluation package is repaired, add a generic run-based orchestrator
that accepts a `CheckpointSource` and handles the shared work:

1. Resolve the requested run.
2. Load its config.
3. Build the evaluation environment and policy.
4. Ask the source for a checkpoint loader.
5. Load weights and run inference.
6. Log and return evaluation results.

MLflow and local-run evaluation entry points should then be thin wrappers that
select a source. The ad-hoc `evaluate_checkpoint(config_path, checkpoint_path)`
entry point remains available for untracked checkpoint files.

## Scope of the Initial Abstraction Change

The first implementation should **not** attempt to repair unrelated evaluation
or CLI breakage. Defer these to the integration pass:

- Re-enable exports in `evaluation/__init__.py`.
- Restore or replace the missing evaluation runtime helpers.
- Adapt evaluation environment and inference setup to the current
  `RunConfig` and `run_inference` APIs.
- Implement the CLI return-summary helper.
- Fix existing interactive CLI construction/config lookup issues.

This separation keeps the source abstraction focused. The known broken
evaluation path should be documented in test results rather than treated as a
regression from this work.

## Tests

Add focused unit tests that do not require a live MLflow server:

- **Base source:** run discovery resolution, unique-prefix matching,
  ambiguous/not-found errors, and interactive input via an injected
  `input_fn`.
- **Local source:** temporary run layout, discovery ordering, config loading,
  periodic and final checkpoint selection, and missing-artifact behavior.
- **MLflow source:** mocked client and artifact downloads for registry/fallback
  discovery, config cleanup/validation, and checkpoint-loader selection.
- **Registry:** registered names map to the expected source classes.
- **Compatibility:** existing checkpoint-loader imports and
  `tests/unit/tracking/test_checkpoint_loaders.py` continue to work.

## Acceptance Criteria

- Both backends implement the same `CheckpointSource` contract.
- Generic code does not import MLflow or construct backend-specific artifact
  paths.
- Existing checkpoint loader callers retain their import path.
- Local discovery works with the repository's artifact directory structure.
- Source and loader tests pass independently of a tracking server.
- Evaluation-package repair remains a separately reviewable follow-up.
