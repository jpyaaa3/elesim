# XY coverage audit

In `workbench/evidence/generated/hug-diameter-20261215`, `bank` matches
`chart-tight` (D100–150). Higher diameters in `chart-extended` have **geometry
only**. Neither estimate establishes lift success.

| D (mm) | Chart/detected (mm²) | Share | Conservative/union | Share | Lattice side −/+ |
|---:|---:|---:|---:|---:|---:|
|100|2734/9255|29.5%|2627/9339|28.1%|30/34|
|110|1372/9357|14.7%|1268/9434|13.4%|45/27|
|125|1469/9154|16.0%|1379/9433|14.6%|45/6|
|140|2026/8210|24.7%|1938/8292|23.4%|45/0|
|150|2199/6484|33.9%|2105/6554|32.1%|45/0|
|175|969/3251|29.8%|903/3444|26.2%|45/0|
|200|649/1425|45.5%|604/1463|41.3%|45/0|

Recompute `geometry.area_metrics` with `geometry/d{D}-xy.npz` and
`lattice-{D}.json` vertices under `study`. Count each 1 mm XY centre once
if any C contact passes inverse, forward, friction (μ ≤ 0.4), collision and
preparation checks at −90° roll. The numerator also requires q inside the
triangle. Unresolved centres in the 500 mm quarter disk (x ≤ 0, y ≥ 0)
remain unknown and excluded.

Repeat `geometry.xy_raster` at 0.5 mm with
`Library("bank", load_evidence=False).kernel`. Group both grids by floored XY.
Count cells with exactly one in-chart solution at all five centres
(one coarse and four fine). Divide by cells with any detected contact on
either grid. This estimates boundary sensitivity without guaranteeing continuous coverage.

All 9,800 in-bank coarse chart centres passed phase command validation.
Neither grid showed in-chart inverse ambiguity. At D140 two near-tangent
roots matched (−125.25, 161.75) outside the chart. At D100, scanning side−
seeds every degree recovered (−106.5, 250.5) outside the chart, raising known
coarse contacts to 9,256.

One q can yield multiple XY centres. Across 54 D100–150 cuts, all 2,430 lattice
poses had contacts and all 2,987 roots round-tripped. The 45-point lattice
misses some feature types. D100 includes 11 in-chart tip− pixel centres.
