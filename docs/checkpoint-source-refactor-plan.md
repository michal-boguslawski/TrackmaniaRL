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

Define the common source and reference abstractions. The interface should be
explicit about which methods vary by backend and which behavior is shared.

- `RunRef`: frozen metadata for one run: `run_id`, `run_name`,
  `experiment_name`, `unique_prefix`, and `start_time`.
- `CheckpointLoader`: an abstract base class with one backend-specific
  `read_state_dict(map_location)` method and a shared concrete
  `load(network, device)` method.
- `CheckpointSource`: an abstract source with the four backend-specific
  methods below, plus a shared concrete `resolve_run(...)` implementation.

Suggested loader interface:

```python
class CheckpointLoader(ABC):
    location: str

    @abstractmethod
    def read_state_dict(
        self, map_location: T.device | str
    ) -> dict[str, T.Tensor]:
        """Read and normalize one checkpoint as a plain state dict."""

    def load(
        self, network: nn.Module, device: T.device | str
    ) -> nn.Module:
        """Read weights and load them into network with strict key matching."""
```

`read_state_dict` owns backend I/O and normalization: unwrap a serialized
`nn.Module` with `.state_dict()`, unwrap a `{"state_dict": ...}` mapping, and
strip `_orig_mod.` prefixes when present. `load` is shared so every backend
uses the same strict `load_state_dict` behavior and error handling. The
`location` is a human-readable path or URI for diagnostics; loaders do not own
run discovery or checkpoint-step selection.

Suggested source interface:

```python
class CheckpointSource(ABC):
    name: ClassVar[str]

    @abstractmethod
    def discover_runs(self, experiment_name: str) -> list[RunRef]: ...

    @abstractmethod
    def load_run_config(self, ref: RunRef) -> RunConfig: ...

    @abstractmethod
    def list_checkpoints(self, ref: RunRef) -> list[int]: ...

    @abstractmethod
    def checkpoint_loader(
        self, ref: RunRef, checkpoint_step: int | None = None
    ) -> CheckpointLoader: ...

    def resolve_run(
        self,
        experiment_name: str,
        identifier: str | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> RunRef: ...
```

`discover_runs` returns runs that have a loadable final model or at least one
periodic checkpoint, newest first. `list_checkpoints` returns available
periodic step numbers in ascending numeric order. A `None` step in
`checkpoint_loader` means the final checkpoint. `resolve_run` handles
discovery, exact/prefix matching, unique-prefix generation, and optional
interactive prompting; this is the source-agnostic behavior currently in the
MLflow evaluation module.

Define `UnknownRunError`, `AmbiguousRunError`, and `CheckpointNotFoundError`
for clear caller-facing failures. All three should subclass `ValueError` to
remain compatible with existing validation/error handling.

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
- List periodic checkpoint steps by listing artifacts under `checkpoints/`
  and parsing `step_<n>` entries.
- Return an `MLflowCheckpointLoader` for either a periodic checkpoint or the
  final model. Missing artifacts may fail lazily when the loader reads them;
  avoid an extra MLflow existence-check request in `checkpoint_loader`.

MLflow-specific client and artifact operations stay inside this implementation.

### `local.py`

Implement `LocalCheckpointSource`, configurable with a logs root:

- Discover runs from the existing
  `logs/<experiment>/<algorithm>/<session>/artifacts` layout.
- Use the stored `config/run_config.yaml` and the shared config loader.
- List periodic checkpoint steps by globbing local step files and parsing
  their numeric suffixes.
- Return a local loader for the selected checkpoint.

For periodic checkpoints, resolve the padded step filename in the local
artifact layout. For the final checkpoint, prefer `final_state_dict.pt`, with
`final_model.pt` as a compatibility fallback. The exact local run identifier
should include enough path components to avoid collisions between experiments
or algorithms. Check for local file existence when constructing the loader and
raise `CheckpointNotFoundError` immediately; this check is local and
inexpensive.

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
that accepts a `CheckpointSource` and handles the shared work. The source
returns a `CheckpointLoader`; the orchestrator remains responsible for
constructing the configured network and calling `loader.load(network, device)`:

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
  `input_fn`; test the shared loader's normalization and strict loading once.
- **Local source:** temporary run layout, discovery ordering, config loading,
  checkpoint listing, periodic and final checkpoint selection, and eager
  missing-file errors.
- **MLflow source:** mocked client and artifact downloads for registry/fallback
  discovery, config cleanup/validation, checkpoint listing, and
  checkpoint-loader selection; missing artifacts should fail during loader
  reads without an extra existence-check RPC.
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
