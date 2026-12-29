# Remaining problems in the GRU diff — excluding test-suite issues

## A. Crash bugs in a real run (verified by smoke-testing)

**A1. Truncation bootstrap crashes on *both* encoder paths — the only remaining hard crash, and CarRacing truncates every episode, so it hits immediately.**
- *GRU:* `encode_successor` returns a `TemporalEncoderOutput`, but `rollout_collector.py` stores it as `extras["final_temporal"]` and `trainer.observe` does `t.extras["final_temporal"][t.truncated]` → `TypeError: not subscriptable`.
- *Conv:* the rewritten `encode_successor` concatenates the **full-batch** history window `(num_envs, stack, D)` with **k-row** final features `(k, 1, D)` → `RuntimeError` whenever fewer than all envs truncate (the old `History.select` code selected rows first; the rewrite dropped that).
- *Design disagreement underneath:* observe's `[t.truncated]` indexing assumes a **full-batch** tensor, but the GRU branch returns **k rows** — even after unwrapping `.features`, a `num_envs`-length bool mask can't index k rows.
- *Recommended fix:* go full-batch, which observe already assumes — build the successor observation for all envs in the collector (fill non-truncated rows with `transition.next_obs`, one line), return `…features` (N, out_dim) from `encode_successor`, and observe works as written for both paths.

## B. Design-level problems

**B1. BPTT length 1.** Minibatching is still `get_iid_minibatches` over single-frame windows (`stack_size: 1`), so every gradient step replays *one* GRU cell application from a stored, detached hidden state. The recurrent weights never receive gradients through time — the GRU's memory is exploited at collection but not trained through, and you pay one GRU kernel launch per transition instead of one batched `(envs, T)` pass. This is the main gap vs. the full-rollout sequence chunks you chose in planning.

**B2. The reset contract is implicit and undocumented.** After removing the reset from `TemporalGRU.forward`, correctness relies entirely on `Policy.act` pre-zeroing `h`/`prev_action` at episode starts and on replay using per-step stored states. That works today (verified), but nothing tells a *future* caller of `Encoder.aggregate` that it must pre-reset the state itself — e.g. the sequence trainer from B1 will need to know this. The contract belongs in the GRU/`aggregate` docstrings, and the dead `mask=done.unsqueeze(1)` in `Policy.encode` plus `episode_mask(dones)` in `train_step` actively *suggest* masking still happens — misleading for both.

**B3. The GRU forward silently assumes `T == 1`.** `x.ndim == 2 → unsqueeze(1)` and `output.squeeze(1)` are fine now but wrong for any multi-step sequence — which is exactly what B1 will introduce. Worth an explicit shape assert now so it fails loudly instead of feeding the actor a `(B, T, D)` tensor later.

## C. API / contract fragilities

**C1. `get()` requires `prev_action` unconditionally while `hidden_state` is conditional** (`rollout_buffer.py`). It works in production only because `Policy.act` happens to always emit both; any other producer of `RolloutStep`s breaks. Same implicit assumption in `trainer.observe`'s direct `t.extras["hidden_state"]`/`["prev_action"]` indexing. Make the contract symmetric — either both always-stored or both conditional — and documented on `RolloutStep`.

**C2. `Encoder.__init__` requires `action_dim` with no default** (`encoder.py`) — a breaking signature change for every external/test caller, and the conv path doesn't need the argument at all. Either give it a default (keyword, conv ignores it) or update all call sites.

**C3. `TemporalGRU.forward` has a required-but-ignored `mask` parameter** — the reset block is commented out, so `mask` is dead but still positional-mandatory, silently accepting garbage.

**C4. `prev_action=None` with `use_prev_action=True` now crashes with `AttributeError` (`None.ndim`)** — the explicit `ValueError` guard from round one was removed. Restore it.

**C5. `*args, **kwargs` swallow-typing** in `Actor.__init__` (no caller passes extras — dead code), `TemporalCNN1D.__init__`, and both temporal `forward`s: a misspelled kwarg is silently ignored instead of raising. Prefer explicit `action_dim: int | None = None`.

**C6. `TemporalGRUSettings` lacks validation bounds** (`out_dim: int`, `num_layers: int`, `dropout: float`) — house style is `PositiveInt` and `0 ≤ dropout < 1`. Also `out_dim` *is* the GRU `hidden_size`; the name invites confusion with the conv encoder's output dim.

**C7. The discriminated union requires the `name:` tag**, so any pre-existing YAML with a `temporal:` block (`manual_profile.yaml`) can no longer load under either variant. That file was already stale, but the tag requirement is now a hard migration step for anyone's old configs.

## D. Modeling nits

**D1. GRU uses PyTorch's default init** (uniform ±1/√hidden), while the rest of the codebase initializes weights orthogonally via `init_layer` — orthogonal init on recurrent weights is the standard choice and cheap to add.

**D2. Known accepted limitation, restating for the record:** stored hidden states come from pre-update weights, so epochs 2+ replay slightly stale states (the RecurrentPPO/R2D2 approximation you opted into, no burn-in). Not a bug — just keep it in mind if value losses look odd late in training.

## E. Docstrings & housekeeping (repo standards per AGENTS.md)

- `encode_successor`: `truncated` documented as "Indices selecting environments" (now the bool vector); return still documented as a plain tensor.
- `RolloutStep`: `Attributes` docstring doesn't list the new `hidden_state`/`prev_action` fields.
- `TemporalEncoderOutput`: documents field `h`, defines `hidden_state`.
- `TemporalGRU`: class docstring says `cfg (TemporalSettings)`; `forward` doesn't document `mask`/`h`/`prev_action`, the hidden-state return, or the `ValueError` (C4); `temporal.py`'s module docstring is still conv-only.
- `Encoder.aggregate`/`forward` and `Policy.encode`/`act`: still promise `(batch, out_dim)` tensor returns — now `TemporalEncoderOutput`.
- `fork()`: docstring still claims the temporal history is deep-copied (it isn't, and never was).
- `Policy.reset()`: the in-body variable annotation `self._hidden_state: T.Tensor | None = None` is a no-op — drop the annotation.
- Commented-out code should be deleted, not parked: the GRU reset block in `temporal.py`, the `History.select` block in `encode_successor`.
- `src/rl_lib/networks/settings/encoder.py` now has mixed CRLF/LF line endings (git warns on every diff).

## F. Unrelated/config notes

- `envs/wrappers/__init__.py` import reorder is orthogonal to the GRU work — fine if it was a cycle fix, but it shouldn't ride along in the same commit.
- `new.yaml` is now a GRU smoke config as the CLI default (`steps_per_env: 32`, `minibatch_size: 32`, video/eval/checkpoint callbacks commented out). Reasonable for iteration; just remember it's a dev profile, not a training profile.

---

**Priority order:** A1 (only remaining crash) → B1 (the design you actually chose) → C1/C2 (contract breaks, they're what the failing tests are symptoms of) → C3–C7, D1, E. Everything in A/B is verified empirically except B1/B3, which are conclusions from the code structure.

## Status review — 2026-12-29

Statuses below reflect the current source and working tree. “Complete” may
include a caveat where the requested in-repository fix is done but a public API
or compatibility limitation remains.

| Item | Status | Current evidence / remaining work |
|---|---|---|
| A1 | **Complete** | Partial truncation plus a full PPO update was smoke-tested for both GRU and Conv. The collector stores the final feature tensor, and the Conv path selects truncated history rows before concatenation. |
| B1 | **Complete** | Sequence minibatches are available and selected by `minibatch_mode: sequence`; chunks are contiguous, split at episode starts, and capped by `minibatch_size`. A sequence-mode rollout/update smoke passed. BPTT is therefore longer than one step, though bounded by chunk length. |
| B2 | **Complete** | GRU reset ownership is documented in `TemporalGRU`, `Encoder.aggregate`, and actor-critic APIs. Replay sequence chunks split at episode starts; the GRU explicitly ignores the compatibility `mask` argument. |
| B3 | **Complete** | GRU input and previous-action shapes are validated; multi-step input is supported. A mismatched previous-action sequence raises `ValueError`. |
| C1 | **Complete** | `hidden_state` and `prev_action` are optional in `RolloutStep`, buffer output, and trainer observation. |
| C2 | **Complete (in-repository callers)** | All repository `Encoder` call sites pass `action_dim`. The constructor still requires it, so callers outside this repository must update. |
| C3 | **Complete** | `mask` is optional and explicitly ignored by `TemporalGRU.forward`; it is no longer a required positional argument. |
| C4 | **Complete** | Missing `prev_action` with `use_prev_action=True` raises a clear `ValueError`; verified by smoke. |
| C5 | **In progress** | `TemporalGRU.forward` now has an explicit signature, but `Actor.__init__`, `TemporalCNN1D.__init__`/`forward`, and `TemporalGRU.__init__` still accept catch-all `*args, **kwargs`. |
| C6 | **In progress** | Positive bounds and hidden-size documentation are present, but `dropout` still permits `1.0`; change `le=1` to `lt=1` to match the plan. |
| C7 | **Not started** | `manual_profile.yaml` still has a tag-less `temporal:` block; validating that mapping against `TemporalSettings` still raises `ValidationError`. |
| D1 | **Complete (working tree)** | Orthogonal GRU weight and constant bias initialization plus tests are present in uncommitted working-tree changes; the filtered CPU suite ran without failures in the GRU initialization tests. |
| D2 | **Complete (accepted limitation)** | Stored hidden states remain rollout-time states and are reused across PPO epochs; no burn-in/state refresh was added. |
| E | **In progress** | The listed API/shape docstrings and the two GRU-specific commented blocks have been corrected/removed. `settings/encoder.py` is still CRLF in the working tree while the index is LF. |
| F | **Informational** | The wrappers import reorder remains in the GRU commit; the registry test failure is a stale expected-name set that omits wrappers already registered, not an import-order regression. The current uncommitted `new.yaml` changes expand the GRU sequence profile (500k steps, 4 envs, video/evaluation enabled); it is no longer the tiny smoke profile described in the original note. |
