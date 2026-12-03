"""Gaia release switch for the stream-detection pipeline (2026-12-03; docs/STREAM_DR4_PLAN.md).

The release comes from the environment variable OCEN_RELEASE (dr3 default, or dr4). DR3 keeps every existing path, so
the DR3 products are untouched. DR4 products go to release subfolders:
    results/streams/X    -> results/streams/dr4/X
    results/plot_data/X  -> results/plot_data/dr4/X
    plots/X              -> plots/dr4/X
Inputs that do not depend on the release (the chord frame, model sprays, the DR3 hand-marked tracks) are read with
`shared(...)`, which never redirects.

Usage
-----
>>> from ocen_stream.release import REL, rp, catalogue
>>> rp("results/plot_data/stream_masks.json")      # release-specific path (Path)
>>> catalogue()                                     # the footprint catalogue of this release
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = os.environ.get("OCEN_RELEASE", "dr3").lower()
if REL not in ("dr3", "dr4"):
    raise ValueError(f"OCEN_RELEASE must be dr3 or dr4, not {REL!r}")
_TOP = ("results/streams/", "results/plot_data/", "plots/")


def rp(rel: str) -> Path:
    """Release-specific absolute path for a repository-relative path under results/streams, results/plot_data or plots.

    For dr3 the path is unchanged. Folders are created for dr4."""
    rel = str(rel)
    if REL == "dr3":
        return ROOT/rel
    for top in _TOP:
        if rel.startswith(top):
            p = ROOT/top/REL/rel[len(top):]
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
    raise ValueError(f"{rel} is not under {_TOP}")


def shared(rel: str) -> Path:
    """Release-independent input (never redirected)."""
    return ROOT/str(rel)


def catalogue() -> Path:
    """Footprint catalogue of the current release."""
    return ROOT/"results/streams/gaia_footprint_dr3.npz" if REL == "dr3" else rp("results/streams/gaia_footprint_dr4.npz")


def catalogue_hash(source_id) -> str:
    """Short hash of a catalogue's source_id array (identity and order), for cache keys."""
    import numpy as np
    return hashlib.sha1(np.ascontiguousarray(source_id, dtype=np.int64).tobytes()).hexdigest()[:12]


def rdir(rel: str) -> Path:
    """Release-specific directory for a repository-relative directory (results/streams, results/plot_data, plots)."""
    rel = str(rel).rstrip("/")
    if REL == "dr3":
        return ROOT/rel
    d = ROOT/rel/REL
    d.mkdir(parents=True, exist_ok=True)
    return d
