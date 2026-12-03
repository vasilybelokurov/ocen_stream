**The specification and code disagree.** The stated shift grid contains **22** qualifying shifts, not 20; the implementation drops both pure-pmdec shifts and adds sky offset **0**, which the preregistration does not list. Consequently, the reported 60/40 placements are not the specified null experiment. [STREAM_DR4_PREREG.md:28](<../../docs/STREAM_DR4_PREREG.md:28>), [dr4_fixed_windows.py:36](<../../bin/streams/dr4_fixed_windows.py:36>)

My recommendation is **no fixed-window detection claim from this run; treat the parallaxes as conditional estimates; keep tier B stopped.**

1. **Fixed-window implementation**

   Excluding pure-pmdec shifts is scientifically plausible if they overlap stream wings, but the erroneous count does not establish that intention. It needs a documented amendment and an overlap check using the actual mask widths. [dr4_fixed_windows.py:13](<../../bin/streams/dr4_fixed_windows.py:13>), [dr4_fixed_windows.py:81](<../../bin/streams/dr4_fixed_windows.py:81>)

   Dropping edge slivers is a defensible numerical safeguard, but changes the background estimator. Moreover, the code tests the **median star-weighted centre**, not whether half the band is available throughout the window. Its footprint check covers only dphi2 boundaries; the latitude check tolerates 1% of observed window stars below 10°, while the catalogue has already removed everything below 8°. This does not establish complete geometric coverage. [dr4_fixed_windows.py:87](<../../bin/streams/dr4_fixed_windows.py:87>), [dr4_fixed_windows.py:95](<../../bin/streams/dr4_fixed_windows.py:95>), [gaia_footprint_query.py:116](<../../bin/streams/gaia_footprint_query.py:116>)

   There is a concrete eligibility inconsistency: `B_side` excludes sides containing fewer than 100 stars; `B_pool` still includes them. I reproduced this with a failing in-memory assertion: one qualifying side and one 99-star side produced `B_side=60`, `B_pool=30.15`. The two estimators therefore need not use the same eligible bands. [dr4_fixed_windows.py:97](<../../bin/streams/dr4_fixed_windows.py:97>)

   The upper-limit inversion itself is correct for **known, fixed B**; I checked its returned Poisson CDF. It does not propagate background uncertainty or bias, so its nominal coverage is not established for these estimated backgrounds. Also, the implemented statistic uses `sqrt(max(B,1))`, deviating from the specified `sqrt(B)` for sparse nulls. [dr4_fixed_windows.py:41](<../../bin/streams/dr4_fixed_windows.py:41>), [dr4_fixed_windows.py:103](<../../bin/streams/dr4_fixed_windows.py:103>)

2. **Insufficient upper/far-end nulls**

   Report **“threshold unavailable; no claim.”** That is the explicit preregistered outcome below 50 placements, and those windows have 40. [STREAM_DR4_PREREG.md:31](<../../docs/STREAM_DR4_PREREG.md:31>), [fixed_windows.json:889](<../../results/plot_data/dr4/fixed_windows.json:889>), [fixed_windows.json:1482](<../../results/plot_data/dr4/fixed_windows.json:1482>)

   The least post-hoc follow-up is a separately labelled amendment: choose placements through a deterministic geometric rule, validate background matching independently of their resulting Z values, then freeze the rule. Adding overlapping placements merely to cross 50 does not repair calibration.

   Even with independent, exchangeable nulls, beating all 40 gives rank probability \(1/41\approx0.024\); beating all 60 gives \(1/61\approx0.016\). A sample maximum does **not** establish a 0.001 false-positive rate. The preregistered maximum fallback itself is therefore insufficient for that interpretation. [STREAM_DR4_PREREG.md:33](<../../docs/STREAM_DR4_PREREG.md:33>)

3. **Gap calibration**

   The threshold is dominated by a different background geometry. The maximizing placement uses offset −10°, one band side, `N=1406`, and `B=1045`; the real window uses two sides, `N=529`, and `B≈421/412`. [fixed_windows.json:406](<../../results/plot_data/dr4/fixed_windows.json:406>), [fixed_windows.json:3](<../../results/plot_data/dr4/fixed_windows.json:3>)

   That supports **background non-transferability**, not proof that the entire excess is estimator error. Keeping the maximum is a conservative veto against claiming detection; it is not a demonstrated calibration of the real window. Removing the troublesome offsets after inspecting their Z values would be post-hoc. The reported Shapiro p-values do not establish exchangeability or validate the extreme tail. [fixed_windows.json:855](<../../results/plot_data/dr4/fixed_windows.json:855>)

   Inspected plot: [fixed-window nulls](<../../plots/dr4/fixed_windows_nulls.png>).

4. **Parallax likelihood**

   **There is a latent correctness bug:** magnitude bins with ≤20 background stars get no KDE, but their on-window stars still consume uninitialized `pb` entries. I reproduced a non-finite posterior using a missing-bin case. I also reconstructed the current selections: every magnitude bin has sufficient controls, so this bug does **not** explain the saved results. [dr4_parallax.py:38](<../../bin/streams/dr4_parallax.py:38>), [dr4_parallax.py:104](<../../bin/streams/dr4_parallax.py:104>)

   Fixing `f` and the KDE is acceptable for an explicitly conditional diagnostic. It is insufficient for calibrated uncertainties: both are estimated, `f` is shared across magnitude bins despite conditioning the background on G, and the corrected sample removes stars without recomputing its membership fraction. These choices require sensitivity and recovery tests. [dr4_parallax.py:99](<../../bin/streams/dr4_parallax.py:99>)

   PM–parallax correlation does **not automatically imply bias**: a correctly centred symmetric selection of a symmetric Gaussian can preserve the parallax mean. Miscentring, asymmetric contamination and population-dependent selection can break that cancellation. The catalogue contains the correlations, but the likelihood uses only marginal parallax errors. [gaia_footprint_query.py:33](<../../bin/streams/gaia_footprint_query.py:33>), [dr4_parallax.py:46](<../../bin/streams/dr4_parallax.py:46>)

   The query truncation is real and absent from the likelihood normalization. For a Gaussian stream with true corrected parallax below 0.5 mas, its threshold is beyond +3σ, so direct stream truncation should be small under that model. Background selection and transfer between control and on-window populations still need checking. [gaia_footprint_query.py:59](<../../bin/streams/gaia_footprint_query.py:59>), [dr4_parallax.py:46](<../../bin/streams/dr4_parallax.py:46>)

   The stream-minus-cluster comparison does not establish cancellation of residual zero points: the cluster has a different magnitude selection, origin restriction and clipping estimator. [dr4_parallax.py:52](<../../bin/streams/dr4_parallax.py:52>), [dr4_parallax.py:78](<../../bin/streams/dr4_parallax.py:78>)

   Numerically, the corrected MS gradient exceeds the CMD expectation by only **1.18 statistical σ**. The last bin differs by **2.12 statistical σ**, before CMD uncertainty or systematics. The summary significance excludes the floor entirely. Calling the mean difference “about 5σ with the floor” assumes 0.010 mas describes the **differential** systematic; the code does not establish its covariance. [stream_parallax.json:80](<../../results/plot_data/dr4/stream_parallax.json:80>), [dr4_parallax.py:114](<../../bin/streams/dr4_parallax.py:114>)

   Inspected plot: [parallax estimates](<../../plots/dr4/stream_parallax.png>).

5. **Tier-B non-convergence**

   The hard null gate plausibly drives the alternating accepted sets, but “period two” is not an established fixed cycle. Relations and tracks continue changing, and the final phi1=20 null significance is **2.626**, outside the packet’s stated 1.5–2.2 range. [stream_dm_fit.py:142](<../../bin/streams/stream_dm_fit.py:142>), [summary.txt:4](<../../results/streams/dr4/iterate_current/summary.txt:4>), [iter3/stream_dm_fit.json:153](<../../results/streams/dr4/iterate_current/iter3/stream_dm_fit.json:153>)

   My principled fix is to remove binary null acceptance from the feedback mechanism: fit the relation using per-bin likelihoods with contamination nuisance terms constrained by controls. Keep detection decisions separate. Validate the revised procedure through full-loop injections and multiple starts; damping alone can stabilize an algorithm without correcting selection bias.

   There is also a data-safety defect: non-convergence only prints a message, leaves last-iteration products at their ordinary paths and returns success. `--start current` actually selects the once-saved backup relation. Failed runs should remain isolated and return a failure status. [stream_iterate.py:42](<../../bin/streams/stream_iterate.py:42>), [stream_iterate.py:74](<../../bin/streams/stream_iterate.py:74>)

Separately:

1. **Verified versus assumed.** I read the implementations, specification, saved results and iteration logs; inspected both plots; reproduced the two eligibility/background bugs with failing in-memory assertions; checked the upper-limit inversion; and counted current KDE coverage. I did not rerun the full analyses or test suite. Background exchangeability, covariance cancellation and the scientific adequacy of the revised estimator remain assumptions. I did not verify the cited 2026 calibration paper.

2. **Strongest argument against my recommendation.** Upper/far-end real statistics exceed their observed null maxima, corrected parallaxes broadly follow the expected trend, and the iteration’s per-bin distances are relatively stable. The failures could mainly reflect an overly brittle decision procedure rather than incorrect astrophysics. That supports an amended analysis, but does not supply the missing calibration. [fixed_windows.json:885](<../../results/plot_data/dr4/fixed_windows.json:885>), [fixed_windows.json:1457](<../../results/plot_data/dr4/fixed_windows.json:1457>), [summary.txt:3](<../../results/streams/dr4/iterate_current/summary.txt:3>)

3. **Checks needed for confidence.** Regression tests for missing/singular KDEs, invalid errors, empty selections, band eligibility and non-convergence status; geometric coverage and PM-mask overlap checks; background comparisons stratified by sky offset, side and magnitude; recovery tests including correlated astrometric errors and query selection; matched cluster/stream calibration checks; and full-loop injection recovery before adopting tier-B outputs. Nothing was modified.