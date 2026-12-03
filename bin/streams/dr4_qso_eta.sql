-- DR4 error scale from CRF4 quasars in the omega Cen footprint table (vasily.ocen_fp_dr4; AGIS solutions). 2026-12-03.
-- eta = (p84 - p16)/2 of value/error; true QSO parallax and PM = 0. Run: psql -d wsdb -A -f bin/streams/dr4_qso_eta.sql
SET statement_timeout='300s';
WITH q AS MATERIALIZED (
  SELECT f.g, f.parallax AS p, f.parallax_error AS e, f.tentative_parallax_bias AS tb, f.pmra/f.pmra_error AS zra, f.pmdec/f.pmdec_error AS zde
  FROM vasily.ocen_fp_dr4 f JOIN gaia_dr4.gaia_crf4 c ON c.source_id = f.source_id
  WHERE c.in_crf4 AND f.astrometry_origin = 'all_source_astrometry' AND f.parallax IS NOT NULL)
SELECT width_bucket(g, ARRAY[0,18,19,19.5,20,20.5]::float8[]) AS gb, count(*) n,
  percentile_cont(0.5) WITHIN GROUP (ORDER BY p) med_plx,
  percentile_cont(0.5) WITHIN GROUP (ORDER BY tb) med_tb,
  percentile_cont(0.5) WITHIN GROUP (ORDER BY (p - tb)) med_plx_corr,
  percentile_cont(0.5) WITHIN GROUP (ORDER BY e) med_err,
  (percentile_cont(0.8413) WITHIN GROUP (ORDER BY p/e) - percentile_cont(0.1587) WITHIN GROUP (ORDER BY p/e))/2 eta_plx,
  (percentile_cont(0.8413) WITHIN GROUP (ORDER BY (p-tb)/e) - percentile_cont(0.1587) WITHIN GROUP (ORDER BY (p-tb)/e))/2 eta_plx_corr,
  (percentile_cont(0.8413) WITHIN GROUP (ORDER BY zra) - percentile_cont(0.1587) WITHIN GROUP (ORDER BY zra))/2 eta_pmra,
  (percentile_cont(0.8413) WITHIN GROUP (ORDER BY zde) - percentile_cont(0.1587) WITHIN GROUP (ORDER BY zde))/2 eta_pmdec
FROM q GROUP BY 1 ORDER BY 1;
