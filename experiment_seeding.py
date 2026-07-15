"""Deterministic seed derivation for Monte Carlo experiment trials."""

from __future__ import annotations

import hashlib
import json


def derive_trial_seed(
    global_seed: int,
    image_name: str,
    scenario_name: str,
    redundancy: float,
    sub_rate: float,
    loss_rate: float,
    run_index: int,
) -> int:
    """Derive a stable 64-bit seed from the complete trial identity."""
    identity = {
        "global_seed": global_seed,
        "image": image_name,
        "scenario": scenario_name,
        "redundancy": redundancy,
        "sub_rate": sub_rate,
        "loss_rate": loss_rate,
        "run_index": run_index,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)
