#!/usr/bin/env python3
"""Compare the stage hashes of check_gpu_stages.py processes (2026-12-04).

Arms are named by the process-name prefix before '_' (A1, A2, ... -> arm A; L1 -> arm L; ...). Reference: process A1.
For each arm: per set, the number of models whose hashes all equal A1's, and the first differing stage (params -> axi -> orb -> tb
-> orbit_r -> rj -> ic -> t0 -> y -> chi -> natt -> m -> e -> chi2) of the others; whether all processes of the arm agree with each
other (reproducible arm). For the 'near' / 'real' sets: per model sd of chi2 over the arm-A processes (sd_proc), and wall time per
arm. Writes OUTDIR/compare.json.
Usage: python bin/streams/gpu_stages_compare.py OUTDIR [OUTDIR2 ...]
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

STAGES = ["params", "axi", "orb", "tb", "orbit_r", "rj", "ic", "t0", "y", "chi", "natt", "m", "e", "chi2"]
P = {}
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/stages_*.json"):
        r = json.loads(Path(f).read_text()); P[r["name"]] = r
arm = lambda n: n.rstrip("0123456789").rstrip("_") or n
arms = defaultdict(list)
for n in sorted(P):
    arms[arm(n)].append(n)
ref = P["A1"]; out = {"processes": {n: dict(host=P[n]["host"], xla=P[n]["xla_flags"], release_cpu=P[n]["release_cpu"], replay=P[n]["replay"]) for n in P}}


def first_diff(a, b):
    for s in STAGES:
        if a[s] != b[s]:
            return s
    return "="


print("processes:", {n: P[n]["host"] for n in sorted(P)})
for A, names in arms.items():
    out[A] = {}
    for sname, S in ref["sets"].items():
        fd = defaultdict(int); same_arm = True
        for n in names:
            rows = P[n]["sets"][sname]["rows"]
            for k, r in enumerate(rows):
                fd[first_diff(r, S["rows"][k])] += 1
                if any(r[s] != P[names[0]]["sets"][sname]["rows"][k][s] for s in STAGES):
                    same_arm = False
        t = np.median([P[n]["sets"][sname]["time"]["dt"] for n in names])
        out[A][sname] = dict(first_diff_vs_A1=dict(fd), reproducible_within_arm=same_arm, n_proc=len(names), median_dt=float(t))
        print(f"arm {A:2s} ({len(names)} proc) {sname:14s}: vs A1 {dict(fd)}; all processes of the arm identical: {same_arm}; batch time {t:.1f} s")
names = arms["A"]
for sname, S in ref["sets"].items():
    C = np.array([[r["chi2"] for r in P[n]["sets"][sname]["rows"]] for n in names])
    sd = C.std(0, ddof=1) if len(names) > 1 else np.zeros(C.shape[1])
    out.setdefault("sd_proc", {})[sname] = dict(chi2_mean=C.mean(0).tolist(), sd=sd.tolist(), median_sd=float(np.median(sd)), max_sd=float(sd.max()))
    print(f"sd_proc (arm A, {len(names)} processes) {sname:14s}: median {np.median(sd):.3g} max {sd.max():.3g}; mean chi2 {np.round(C.mean(0)[:6], 2).tolist()} ...")
Path(sys.argv[1], "compare.json").write_text(json.dumps(out, indent=1))
