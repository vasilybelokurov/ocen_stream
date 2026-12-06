# Reviewer A, round 3 (final): verdicts, ranked issues, open disagreements (2026-12-06)

New this round: `midpoint.py` -> `midpoint.txt`, `midpoint_fardal.json`. This is 6 Fardal models (bank 7, CPU) at the midpoint of the
straight line from final1 (angle 9.5) to pop1 (angle 29.2). On the line that point scores 108.7.
- Moving pmra by u -0.10/-0.05/+0.05 gives 113.7 / 111.8 / 107.3.
- Moving the distance by u -0.10/-0.05/+0.05 gives 287 / 197 / 150.
So the barrier is not an artefact of the straight line in these two coordinates. This corrects my round-2 phrase "one shallow valley".
Fardal has two low regions: angle 9.5-16 at 81-89, and angle ~29 (pop1) at 94. Between them is a ridge of at most ~26 above final1.
Its true height is unknown without a profile.

## Responses to B's round 2
- **PM-fit end (A-F1):** I accept B's hi26 and jackknife result. With PM fits ending at 25 or 26 the December points rank first;
  the flip needs the end at 28, where there is no stream signal. A-F1 is narrowed to "the October ranking was an artefact of the
  phi1-28 fit range". Two caveats remain:
  - B's point that the CMA points have a home advantage on new24.
  - My estimator check (round 2): local fit vs spline moves the PM blocks by 10-70. B has not addressed it, and it is independent of
    the fit end.
- **Cluster-PM prior (A-F2):** I accept that "reverses" was too strong. At sigma 0.022 pop1 leads by 1.8. At 0.025 Chen leads by 2.
  All gaps are within noise, so it is a tie. What stands is that C1's 13-unit Fardal margin (81 vs 94) disappears once the measured
  cluster PM carries any weight (B's table: 95.7 vs 95.1 at 0.025).
- **Density (B-F5):** I still disagree; see below.

## (1) Verdicts

| claim | verdict | decisive evidence |
|---|---|---|
| C1: CMA is much better than October | holds with caveat | 81.3 vs pop1 93.9 on new24 and hi26 (B). But the margin is bought by a +4 sigma cluster pmra (a tie under any PM prior), it is conditional on PM fits ending at 25-26, and the October angle region was never optimised on new24 |
| C2: the laws fit equally well | holds with caveat | Delta 1.6 is below the release-seed noise (no seed term in the report), both fits are rejected (chi2/nu 5.4), and the PM estimator choice moves Chen by much more than 1.6. Read it as "not separable by this chi2" |
| C3: angle, q, v_c, d not determined | holds | Fardal alone has low regions at angle 9.5-16 and ~29 within Delta chi2 ~13; the two laws differ by 37 deg |
| C4: Chen settled, Fardal not | holds with caveat | Fardal: two regions, finalists spread. Chen: two runs agree, but there is no profile and no traces, and the straight lines out of the Chen point all score > 480. "Settled" means "locally converged", not "global" |
| C5: the pmra box edge limits both fits | fails as worded | The 1-D slice minimum is at the edge (Fardal u 1.015, Chen 0.994); moving beyond the edge gains < 0.5. The real issue is a 4-sigma tension with the measured cluster PM, not the box |
| C6: both fits are acceptable | fails | chi2 79-81 on 15 dof (p ~ 1e-10); 6 Fardal knots with \|z\| > 2.5; a shared pmdec gradient across the cluster that no fit removes (B) |
| October (angle 28-32, d 5.78) | fails as a result, holds historically | It was the right optimum for the phi1-28 vector, which is now superseded. On new24 it is 94 at pop1 (main_best 104.6), with d at the box edge. "Angle 28-32" survives only as the second Fardal region |

## (2) Issues that matter, ranked

1. **The PM estimator differs between data and model.** The data use spline knot values; the model uses a local ±1.5 deg linear fit
   that is two-sided at the end knots. My crude spline check moves the PM blocks by 10-70 and could reverse both C1 and C2.
   Test: run the data's spline mixture fit on model Asimov stars at the four points and score spline against spline. Cost: CPU only,
   about 1 h per point, no new sprays.
2. **The cluster pmra is 4 sigma off its measured value in both December fits.** C1's margin depends on it.
   Test: a CMA profile at pmra fixed to -3.25 (or with the user's chosen PM prior), 2k models per law. Cost: ~1 GPU-h per law.
   Before that, the user needs to decide the sigma (0.022 vs VB21's 0.025 floor).
3. **The global optimum is not established.** The Fardal pre1/4/5/6 starts (angle 26-34, d at the 5.28 edge) were stopped at 1000
   models. The pop1 region was never optimised on new24.
   Test: continue pre1/4/5/6 and run CMA from pop1, 4000 models each. Cost: ~5 GPU-h. Also export the cma_*.json traces (free).
4. **The release-seed noise is missing from the report** (C2).
   Test: re-score both finalists on the two alternative seed input sets (s3150003/4), 4 banks x 4 offsets each. Cost: ~100 models,
   ~0.1 GPU-h.
5. **The height of the Fardal ridge between angle 16 and 29** (C3, literature angle).
   Test: a profile with angle fixed at 20 and 25, 2k models each. Cost: ~1 GPU-h.
6. **Along-stream density** (whether to add it): it needs model photometry first (see below). This is not a law test yet.

## (3) Remaining disagreements with B (neutral)

- **Density as a law discriminator.**
  - B: Chen puts too much stream near the cluster (share 0.67 vs data 0.35), so density, which the chi2 ignores, goes against Chen.
  - A: at the same parameters both laws give 0.47. The CMA-point difference comes from their different bar and orbit parameters. The
    data counts are not mass-weighted: the far end is nearer, and the G<20 cut adds an estimated ×1.5 there. So no current model can
    be judged on this without model photometry.
  - Unresolved until model photometry exists.
- **How large the PM-end sensitivity is.**
  - B: the 25/26 ends agree, so the issue is minor.
  - A: agreed for the fit end. The local-fit-vs-spline estimator remains, untested by B.
- **The cluster-PM prior form.**
  - B: an independent Gaussian double-counts the VB21 systematic, which the near-cluster stream stars share.
  - A: agreed that it is a user decision. My point is only that C1's margin does not survive any PM weight. We agree the result is a
    tie; we disagree on whether to call that "C1 fails" (A leaned that way in round 1) or "C1 holds with caveat" (both of us now).
- **Literature angle.**
  - B: pop1 (29 deg) is the only literature-consistent point and it is 12-13 worse.
  - A: agreed on the number. With chi2/nu ~5 and the ridge of at most 26, I would not call a 13-unit gap a rejection of the
    literature angle.
