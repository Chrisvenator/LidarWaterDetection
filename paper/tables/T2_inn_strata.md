# T2. Inn no-look test by stratum (strict scoring)

| stratum | method | metric | n | blocks | seed 42 [95%] | seed 43 | right, seed 42 | abstained, seed 42 |
|---|---|---|---|---|---|---|---|---|
| A all no-look | pipeline, flags off | balanced accuracy | 175650 | 191 | 0.986 [0.982, 0.989] | 0.985 | 173598 | 1777 |
| A all no-look | pipeline, flags on | balanced accuracy | 175650 | 191 | 0.997 [0.996, 0.998] | 0.996 | 175367 | 0 |
| A all no-look | bootstrap alone | balanced accuracy | 175650 | 191 | 0.695 [0.664, 0.741] | 0.695 | 147659 | 25695 |
| A all no-look | elevation rule | balanced accuracy | 175650 | 191 | 0.952 [0.914, 0.979] | 0.952 | 171224 | 0 |
| A all no-look | reflectance threshold | balanced accuracy | 175650 | 191 | 0.693 [0.637, 0.774] | 0.693 | 147602 | 0 |
| A all no-look | pipeline, flags off - elevation rule | paired difference | 175650 | 191 | 0.034 [0.007, 0.070] | 0.033 | 2374 |  |
| B new only | pipeline, flags off | balanced accuracy | 10826 | 59 | 0.971 [0.953, 0.986] | 0.971 | 10529 | 233 |
| B new only | pipeline, flags on | balanced accuracy | 10826 | 59 | 0.989 [0.982, 0.995] | 0.989 | 10735 | 0 |
| B new only | bootstrap alone | balanced accuracy | 10826 | 59 | 0.722 [0.651, 0.810] | 0.722 | 8995 | 1733 |
| B new only | elevation rule | balanced accuracy | 10826 | 59 | 0.947 [0.876, 0.999] | 0.947 | 10479 | 0 |
| B new only | reflectance threshold | balanced accuracy | 10826 | 59 | 0.654 [0.577, 0.754] | 0.654 | 8556 | 0 |
| B new only | pipeline, flags off - elevation rule | paired difference | 10826 | 59 | 0.024 [-0.032, 0.102] | 0.024 | 50 |  |
| C Land_below_waterline | pipeline, flags off | land recall | 2249 | 10 | 0.920 [0.879, 0.946] | 0.922 | 2070 | 94 |
| C Land_below_waterline | pipeline, flags on | land recall | 2249 | 10 | 0.997 [0.996, 1.000] | 0.999 | 2243 | 0 |
| C Land_below_waterline | bootstrap alone | land recall | 2249 | 10 | 0.374 [0.224, 0.486] | 0.374 | 841 | 1408 |
| C Land_below_waterline | elevation rule | land recall | 2249 | 10 | 0.000 [0.000, 0.000] | 0.000 | 0 | 0 |
| C Land_below_waterline | reflectance threshold | land recall | 2249 | 10 | 0.410 [0.237, 0.522] | 0.410 | 923 | 0 |
| C Land_below_waterline | pipeline, flags off - elevation rule | paired difference | 2249 | 10 | 0.920 [0.879, 0.946] | 0.922 | 2070 |  |
| D Landzunge | pipeline, flags off | land recall | 2121 | 8 | 1.000 [1.000, 1.000] | 1.000 | 2121 | 0 |
| D Landzunge | pipeline, flags on | land recall | 2121 | 8 | 1.000 [1.000, 1.000] | 1.000 | 2121 | 0 |
| D Landzunge | bootstrap alone | land recall | 2121 | 8 | 1.000 [1.000, 1.000] | 1.000 | 2121 | 0 |
| D Landzunge | elevation rule | land recall | 2121 | 8 | 0.040 [0.000, 0.092] | 0.040 | 84 | 0 |
| D Landzunge | reflectance threshold | land recall | 2121 | 8 | 1.000 [0.998, 1.000] | 1.000 | 2120 | 0 |
| D Landzunge | pipeline, flags off - elevation rule | paired difference | 2121 | 8 | 0.960 [0.908, 1.000] | 0.960 | 2037 |  |
| E geometry-water | pipeline, flags off | count | 36 | 3 | 3 of 36 | 2 of 36 | 3 | 1 |
| E geometry-water | pipeline, flags on | count | 36 | 3 | 5 of 36 | 6 of 36 | 5 | 0 |
| E geometry-water | bootstrap alone | count | 36 | 3 | 21 of 36 | 21 of 36 | 21 | 14 |
| E geometry-water | elevation rule | count | 36 | 3 | 36 of 36 | 36 of 36 | 36 | 0 |
| E geometry-water | reflectance threshold | count | 36 | 3 | 13 of 36 | 13 of 36 | 13 | 0 |

- A all no-look points; B points outside every old development label; C land 1.6 m below the water level; D gravel spit at the level; E bright points under a few cm of water at the bank.
- C and D carry land only (land recall), E water only (counts, 3 blocks, no interval).
- Pre-registered criterion (protocol section 6): holds.
- C lies wholly inside the old development regions; 94% of A does too.
- Flags-on rows are development-era and decide nothing.
