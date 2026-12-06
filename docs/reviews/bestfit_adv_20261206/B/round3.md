# Reviewer B, round 3 (final): verdicts, ranked issues, open disagreements (2026-12-06)

No new model evaluations in this round. Everything below comes from my rounds 1-2 (B/) and A's rounds 1-2 (A/).

## 1. Verdicts

**C1 (CMA is much better than October): holds, with caveats.**
- On the current vector, and on the end-26 variant, the CMA points beat pop1 by 11-13 and main_best by 23-28 (B/rescore2_log.txt).
  The ranking flips only for PM fits that run to phi1 28, where the data show no stream.
- Three caveats:
  - pop1 lies on the same Fardal valley as final1 (A/lines.txt: straight-line barrier 27 at most), so this is a slope along one
    valley floor, not a new basin.
  - Delta 13 is not significant when chi2/nu is about 5.
  - With a spline estimator for the model, Fardal's PM lead over main_best falls from 15 to 4 (A, indicative only).

**C2 (Fardal and Chen fit equally well): holds, with a caveat.**
- The gap of 1.6 is below the release-seed noise, and both fits are rejected (p about 1e-10).
- The estimator choice alone may move Chen by tens of chi2 (A: +70, indicative), so "equal" is fragile.

**C3 (bar, halo, v_c, distance not determined): holds for Fardal; open for Chen.**
- Fardal runs along a valley from angle 9.5 to 29 within about 13-27 (pop1; A/lines.txt).
- Chen looks like an isolated point at 47 deg: straight lines toward angle 30 cost 500-1100. A curved valley is not excluded.

**C4 (Chen settled, Fardal not): Fardal part holds; Chen part holds weakly.**
- Two Chen starts agree (79.6 / 79.7).
- But there are no CMA traces in the repo, pmra sits at the box edge, and the angle is close to the 50 deg edge. My slice puts the
  minimum inside the box (92 at 50 deg).

**C5 (the pmra box edge limits both fits): fails as worded; a real tension underneath.**
- A's slice shows the edge does not bind: the minimum is at -3.159/-3.163, gaining less than 0.5 beyond the edge.
- The real issue is that both fits want the cluster pmra 4 sigma from the Gaia value. Along the Fardal valley, keeping the Gaia value
  costs at most about 13 (pop1).

**C6 (both fits acceptable apart from the far-end width and two pmdec knots): fails.**
- chi2/nu is 5.4.
- Six or more knots have |z| > 2.5.
- Every fit (Fardal, Chen, October) shares a ~0.3 mas/yr pmdec gradient across the cluster that the data do not show.
- The model's own errors are small, so they do not mask this.

**October result: valid for its vector; "angle 28-32" does not hold as a measurement.**
- On the old vector it was the correct optimum: the CMA point scores 159.6 there.
- On the current vector pop1 is 12.6 above the valley floor.
- Its distance of 5.78 sits at the box edge, 7 sigma from Baumgardt & Vasiliev 2021.
- Defensible wording: "the Fardal valley includes angles 24-29, near the literature value 28-33 deg (Wegg+2015), at Delta chi2 13-18".

## 2. Issues that matter, ranked

1. **The data and the model are measured differently at the PM knots.**
   - The data use spline knots (a mixture likelihood); the model uses a local ±1.5 deg fit. A shows this moves PM chi2 by 10-70 and
     could reverse C1 and C2.
   - Test: run the data's spline fit (stream_spline_fit, same knots and domain) on stars drawn from the model at 4-5 key points
     (Fardal final1, pop1, main_best, Chen final1), then score spline against spline.
   - Cost: about a day of coding, then minutes per point on CPU.
2. **The model cannot fit the data (chi2/nu about 5).**
   - Signs: the shared pmdec gradient across the cluster, and the 4-sigma pull on the cluster pmra.
   - Until this is understood, no Delta chi2 below about 15 means much.
   - Test: refit with the cluster PM held at the Gaia value, both laws, about 2k models each (about 1-2 GPU-h). Then the user decides
     how to treat the cluster PM (flat box or Gaussian).
3. **The global optimum is not established.**
   - Fardal: the October-angle starts were dropped at about 122 with the distance on the lower edge, and no CMA run started from pop1.
   - Chen: no profile in angle.
   - Test: CMA from pop1 on the current vector; continue Fardal starts pre1/4/5/6; a Chen profile at angle 30 and 40. About 5 GPU-h.
4. **The report chi2 has no release-seed term.** The 1.6 law gap cannot be judged without it. Test: rescore the finalists on 3 release
   seeds (about 1 GPU-h).
5. **The along-stream density is unused.**
   - It does not test the law (A), but it argues against the Chen CMA point.
   - Test: give the model photometry (isochrone, luminosity function, G and CMD masks) and compare the phi1 counts. Several days.
6. **Where the PM fits end: settled for 25 vs 26** (the ranking is the same). Only an end at 28 flips it, and that region has no
   stream. No further test needed unless the user revisits the end.
7. **Literature consistency** (bar angle, the distance edge in October): a reporting issue. Quote the valley range, not the best point.

## 3. Remaining disagreements with A

- **Gaussian prior on the cluster PM.**
  - A: with sigma 0.022 the ranking reverses (pop1 95.2 < Chen 97.0 < Fardal 100.0).
  - B: the order depends on sigma. At 0.025 (the systematic floor in Vasiliev & Baumgardt 2021) it is Chen 93.1 < pop1 95.1 < Fardal
    95.7. All gaps are inside the noise, so this is a tie.
  - Both agree the arithmetic is right.
- **Density.**
  - A: not evidence for or against either law. Matched parameters give the same near-end share, and the far end is boosted by
    selection, estimated at about 1.5x.
  - B: agrees it is not a law test. But for the Chen CMA point to match, selection would have to inflate the observed ratio by about
    4.6 (1.93 / 0.42). A's distance estimate gives about 1.5. Crowding near the cluster lowers the data counts there and pushes the
    same way, but it would have to supply the remaining factor of about 3.
  - For the Fardal points, the ratio needed is 1.5-2.0, which A's estimate already covers.
  - Both agree it stays open until the model has photometry.
- **Bar angle against the literature.**
  - A: not established, because the Fardal valley reaches 24 deg at Delta chi2 ≤ 18.
  - B: the reported best points disagree; the Fardal family reaches the literature range only at Delta 13-18, and Chen does not
    reach it at all on straight lines.
  - Both agree the best-point angles should not be quoted as measurements.
- **Size of the estimator effect.** A treats it as possibly reversing C1 and C2. B treats A's Chen +70 as unestablished, because the
  stand-in spline gives implausible end values (A says the same). Both agree the like-for-like Asimov test settles it.
