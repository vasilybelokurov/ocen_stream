# Fardal vs Chen release laws: code check, simple set-ups, and a repeat of the Chen et al. N-body test (2026-12-05)

## Summary

- **Our sprays are the authors' code.** On identical inputs (pop1 orbit, our host forces, our random draws; 512,000 particles), our
  GPU-pipeline release equals the reference functions of Chen et al. to rounding error (1e-15 of the offset size), for both laws.
- **Repeat of the paper's test (Sec. IV).** Four falcON N-body runs of a 10^5 Msun King W = 8 cluster in McMillan17 (apocentre
  40 kpc, 3 Gyr; circular and e = 0.6, in-plane and polar), against the authors' sprays driven by the N-body mass loss:
  - reproduced: Chen matches the N-body much better in action space (D_KL 0.02-0.08 vs Fardal 0.2-0.7) and in the radial-velocity
    spread (Chen within 1-6%; Fardal ~33% low on circular orbits);
  - not reproduced: the paper says Fardal streams are 15-50% narrower than N-body; here Fardal is 13-34% **wider** in-plane and
    ~10% narrower on the polar eccentric orbit. Chen is within ~6-20% of the N-body width.
- **Chen is narrower than Fardal in every set-up** (0.82-0.95 of Fardal's width in the repeat; ~0.8 in simple gala set-ups), as in
  our omega Cen model. So the narrow Chen stream in our fits is the law itself, not a code error, and the N-body supports it.
- **Speed:** in our pipeline Chen is ~40% cheaper near good fits (0.62 vs 1.03 GPU-s per model), equal far from them.
- **Open:** whether Chen's law holds at omega Cen's mass (3.3e6 Msun, above its 1e4-1e6 calibration), pericentre ~2 kpc and with the
  bar. The paper's tests are at 1e5 Msun and pericentre >= 10 kpc.

## 1. Background

The two laws set only the initial offsets of escaping stars from the cluster; the potential, cluster orbit, release times,
integration and scoring are shared. Fardal+2015 (gala-modified, as our pipeline) puts stars at 2 r_J on the line to the Galactic
centre with the velocity of the orbit's angular rate; Chen+2025 ([arXiv:2408.01496](https://arxiv.org/abs/2408.01496)) at
1.6 r_t, ~30 deg off that line, launched at the escape speed in a tilted direction (details: `docs/CHEN_RELEASE_PLAN.md`).

At the Fardal-fitted best point (`main_best`) Chen gives chi2 248.8 vs Fardal 104.6, a ~2 deg track offset at phi1 0-12 and a
~40% narrower stream (`plots/chen_vs_fardal_point.png`, `plots/chen_vs_fardal_point_maps.png`). An adversarial review on
2026-12-04 found no bug. The paper reports the opposite width ordering (Fardal too narrow), which prompted the checks below.

## 2. Our code vs the authors' reference code

`bin/streams/check_spray_vs_reference.py`. Reference: `create_ic_chen25`, `create_ic_fardal15` and helpers from
[github.com/ybillchen/particle_spray](https://github.com/ybillchen/particle_spray) (agama notebook; MIT; copied verbatim into
`bin/streams/chen2025_repeat.py`). Same orbit at the 256,000 release epochs of pop1, our host d2Phi/dr2, our draws injected (Chen:
their 6-column draw built from our 5 normals with corr(r, alpha) = -0.7; Fardal: our 4 rows in their call order).

| Compared | max difference |
|---|---|
| frame matrices | 6e-16 |
| r_J | 7e-16 (relative) |
| Fardal initial conditions | 1.0e-15 of the offset size |
| Chen initial conditions | 1.4e-15 of the offset size |

The one deliberate difference (we use the cluster mass inside r_J, they the total mass; ratio 0.986-1.000) leaves the median
offsets unchanged.

## 3. Simple set-ups (gala)

`bin/streams/chen_fardal_simple.py`, `plots/chen_fardal_simple.png`. gala 1.9.1, MWPotential2014, Plummer progenitor of constant
mass, uniform release. Width = std of the angle out of the orbital plane.

| Case | Chen / Fardal(gala): width | length | V_R spread |
|---|---|---|---|
| C1 1e5 Msun, circular 20 kpc | 0.79 | 0.75 | 0.74 |
| C2 1e5, apo 20 / peri 5 kpc | 0.77 | 0.50 | 0.81 |
| C3 3.3e6, apo 20 / peri 5 | 0.78 | 0.86 | 1.00 |
| C4 1e5, omega Cen-like (apo 7, peri 1.9, retrograde, 1 Gyr) | 0.66 | 0.35 | 0.84 |
| C5 3.3e6, omega Cen-like | 1.05 | 0.90 | 1.05 |

Fardal without progenitor gravity (as in the paper) changes its width by ~1%.

## 4. Repeat of the paper's N-body comparison

`bin/streams/chen2025_repeat.py`; plots `plots/chen2025_repeat_{circ,ecc}_{plane,polar}.png`; numbers
`results/streams/chen2025_repeat.json`.

**Protocol (paper Sec. II.1, IV; our choice where not stated, NS):** McMillan17 static host (external field, NS); King W = 8,
M0 = 1e5 Msun, 10^4 particles of 10 Msun, outer radius = tidal radius of their Eq. 1; falcON (pyfalcon), P1 kernel, softening 1 pc,
leapfrog, step 2^-13 time units (0.12 Myr), 3 Gyr; start at apocentre 40 kpc, circular or Rapo/Rperi = 4, velocity in the disc
plane or along z. Bound mass: energy in the cluster's own field < 0 (NS details), every 5 Myr (NS). Sprays: one star each time M(t)
drops by 10 Msun, trailing or leading with equal probability; Chen with the progenitor (Plummer 4 pc, mass M(t)) moving on the
host-only orbit (NS); Fardal+2015 (dispersions 0.4) without progenitor gravity. Measures in the Galactocentric frame with x on
the progenitor and z along its angular momentum; std over all escaped stars of both arms (NS); action D_KL with Gaussian KDE (NS
bandwidth). Circular: last snapshot; eccentric: last pericentre and apocentre.

**Check of the N-body:** final bound mass 0.707 M0 for the eccentric in-plane run (paper's fiducial: 0.70-0.72); circular runs
lose ~4% (paper: 5-50% over its whole suite).

**Results (ratio of std to N-body; D_KL of spray vs N-body):**

| Orbit (snapshot) | width phi2 Chen / Fardal | mu_phi2 Chen / Fardal | V_R Chen / Fardal | D_KL Chen / Fardal |
|---|---|---|---|---|
| circular, plane | 1.15 / 1.34 | 1.13 / 1.25 | 1.01 / 0.68 | 0.08 / 0.41 |
| eccentric, plane (peri) | 0.93 / 1.13 | 0.91 / 1.03 | 0.99 / 0.99 | 0.05 / 0.68 |
| eccentric, plane (apo) | 0.94 / 1.15 | 0.92 / 1.06 | 0.99 / 1.02 | 0.04 / 0.64 |
| circular, polar | 1.20 / 1.33 | 1.07 / 1.12 | 1.03 / 0.65 | 0.06 / 0.22 |
| eccentric, polar (peri) | 0.85 / 0.90 | 0.85 / 0.84 | 1.00 / 0.99 | 0.02 / 0.64 |
| eccentric, polar (apo) | 0.84 / 0.89 | 0.88 / 0.87 | 1.06 / 1.00 | 0.03 / 0.62 |

| Paper's claim (Sec. IV) | Here |
|---|---|
| Chen D_KL < 0.15 (circular), < 0.1 (e = 0.6) | 0.02-0.08: reproduced |
| Fardal D_KL 1.6-2 (circular plane), 0.6-1 (circular polar), 0.4-1 (e = 0.6) | 0.41, 0.22, 0.62-0.68: Fardal worse than Chen, lower than paper on circular orbits |
| Fardal V_R ~30% low (circular), 40% low (e = 0.6) | 32-35% low circular: reproduced; ~1.0 eccentric: not |
| Fardal width 15-30% low (circular), 30-50% low (e = 0.6) | 33-34% **high** circular, 13-15% high eccentric plane, 10% low eccentric polar: not reproduced |
| Chen width within ~10% (circular ~20% wide) | 15-20% wide circular, 6-16% narrow eccentric: roughly |

## 5. Speed

Same pipeline, only the initial offsets differ. GPU (CSD3 A100), batch timings of the 2026-12-04 stage test: near the mock truth
1.03 s (Fardal) vs 0.62 s (Chen) per model; far from good fits 1.69 vs 1.65 s. Largest number of integrator attempts for one star at
`main_best`: 8,941 (Fardal) vs 869 (Chen). Likely reason (not verified): Fardal stars start slowly at 2 r_J and linger near the
cluster, needing small steps; Chen stars leave at the escape speed.

## 6. Caveats

- Width is a plain std over all escapers of both arms; the phi2 histograms show similar cores, with broader Fardal wings. A robust
  width (MAD or a Gaussian core fit) has not been computed and could shrink the differences.
- One random seed per run; circular runs have only ~370 escapers.
- The radial-velocity std at pericentre is dominated by the along-stream gradient, so it is insensitive there.
- The paper's N-body outputs and measurement scripts are not public; the choices marked NS may differ from theirs.
- All N-body tests are at 1e5 Msun and pericentre >= 10 kpc; omega Cen is 3.3e6 Msun with pericentre ~2 kpc inside a barred
  potential.

## 7. Next steps

1. Robust widths from the same runs (minutes).
2. The same N-body test for an omega Cen-like cluster and orbit (mass 3.3e6 Msun, pericentre ~2 kpc; ~10 min per run on the Mac):
   does Chen still match the N-body there?
3. Refits of the data under both laws (after the mock recoveries now running on CSD3 pass).
