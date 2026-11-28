"""Immutable CPU snapshots for asynchronous model-artifact writes."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from typing import Any

import torch


def snapshot_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Copy a model state dictionary into independent CPU-owned values.

    Tensor values are detached, moved to CPU, and cloned so later optimizer
    updates cannot change the queued snapshot. Non-tensor values and optional
    ``_metadata`` are deep-copied.

    Args:
        state_dict: State dictionary captured from a model.

    Returns:
        An independent state dictionary whose tensor values are on CPU.
    """
    snapshot = OrderedDict() if isinstance(state_dict, OrderedDict) else {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            snapshot[key] = value.detach().to(device="cpu").clone()
        else:
            snapshot[key] = deepcopy(value)

    if hasattr(state_dict, "_metadata"):
        snapshot._metadata = deepcopy(state_dict._metadata)
    return snapshot
