from __future__ import annotations

import os

import torch


def configure_cpu_threads(default: int = 1) -> int:
    """Avoid severe CPU oversubscription in small scientific workloads."""
    requested = int(os.environ.get("GNN_TRAJGAN_NUM_THREADS", default))
    requested = max(requested, 1)
    torch.set_num_threads(requested)
    try:
        torch.set_num_interop_threads(min(requested, 2))
    except RuntimeError:
        pass
    return requested
