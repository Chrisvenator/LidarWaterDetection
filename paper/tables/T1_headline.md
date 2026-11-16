# T1. Headline results, both sites, one configuration

| site | method | metric | seed 42 [95%] | seed 43 |
|---|---|---|---|---|
| Inn | pipeline, flags off | balanced accuracy, strict | 0.986 [0.982, 0.989] | 0.985 |
| Inn | pipeline, flags on | balanced accuracy, strict | 0.997 [0.996, 0.998] | 0.996 |
| Inn | bootstrap alone | balanced accuracy, strict | 0.695 [0.664, 0.741] | 0.695 |
| Inn | elevation rule | balanced accuracy, strict | 0.952 [0.914, 0.979] | 0.952 |
| Inn | reflectance threshold | balanced accuracy, strict | 0.693 [0.637, 0.774] | 0.693 |
| Inn | pipeline, flags off - elevation rule | balanced accuracy, strict, paired | 0.034 [0.007, 0.070] | 0.033 |
| Inn | pipeline, flags off | balanced accuracy, water-vs-rest | 0.995 [0.992, 0.997] | 0.995 |
| Inn | pipeline, flags on | balanced accuracy, water-vs-rest | 0.997 [0.996, 0.998] | 0.996 |
| Inn | bootstrap alone | balanced accuracy, water-vs-rest | 0.976 [0.959, 0.991] | 0.976 |
| Inn | elevation rule | balanced accuracy, water-vs-rest | 0.952 [0.914, 0.979] | 0.952 |
| Inn | reflectance threshold | balanced accuracy, water-vs-rest | 0.693 [0.637, 0.774] | 0.693 |
| Inn | pipeline, flags off - elevation rule | balanced accuracy, water-vs-rest, paired | 0.043 [0.016, 0.079] | 0.043 |
| Pielach | pipeline, flags off | F1, water-vs-rest | 0.903 [0.821, 0.946] | 0.906 |
| Pielach | pipeline, flags on | F1, water-vs-rest | not run | not run |
| Pielach | bootstrap alone | F1, water-vs-rest | 0.755 [0.604, 0.846] | 0.755 |
| Pielach | elevation rule | F1, water-vs-rest | 0.928 [0.868, 0.968] | 0.928 |
| Pielach | reflectance threshold | F1, water-vs-rest | 0.741 [0.643, 0.809] | 0.741 |
| Pielach | pipeline, flags off - elevation rule | F1, water-vs-rest, paired | -0.025 [-0.074, 0.008] | -0.021 |
| Pielach | pipeline, flags off | balanced accuracy, water-vs-rest | 0.879 [0.808, 0.934] | 0.882 |
| Pielach | pipeline, flags on | balanced accuracy, water-vs-rest | not run | not run |
| Pielach | bootstrap alone | balanced accuracy, water-vs-rest | 0.779 [0.700, 0.842] | 0.779 |
| Pielach | elevation rule | balanced accuracy, water-vs-rest | 0.853 [0.741, 0.942] | 0.853 |
| Pielach | reflectance threshold | balanced accuracy, water-vs-rest | 0.731 [0.649, 0.798] | 0.731 |
| Pielach | pipeline, flags off - elevation rule | balanced accuracy, water-vs-rest, paired | 0.025 [-0.046, 0.091] | 0.029 |

- Inn: no-look regions, n = 175,650 (129,980 water, 45,670 land), 191 ten-metre blocks; scored once (paper_context.md section 15).
- Pielach: Mandlburger matches, n = 26,645, 28 ten-metre blocks; scored once (section 14).
- Configuration on both sites: `derive_site_config`, sheet bootstrap, all three optional flags off, from-scratch fit.
- Strict scoring: an abstention (uncertain, or unlabelled by the bootstrap) is wrong whatever the truth. Water-vs-rest: abstention counts as not water. The two sites share only the water-vs-rest balanced accuracy; Pielach was never scored strictly.
- Intervals: 95% percentile, 2,000 resamples of 10 m blocks; differences paired.
- Elevation rule: water iff z < modal water level + 0.05 m.
- Reflectance threshold: Inn, fixed +0.25 dB; Pielach, Otsu over all points. Different rules, both untuned on the test labels.
- Pielach with flags on: not run; scoring it now would be a new evaluation on a used-up test set. The Inn flags-on row is development-era (flags tuned on the same area).
