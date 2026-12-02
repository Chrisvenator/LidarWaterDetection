# T3. What each stage contributes (F1, seed 42)

| arm | Inn, unified | Pielach, unified | Inn, surface bootstrap (s. 13) | Pielach, z-bands (s. 13) | Pielach, shipped weights (s. 13) |
|---|---|---|---|---|---|
| 1 full pipeline (WCN+XGB -> geometry) | 0.994 [0.992, 0.997] | 0.903 [0.821, 0.946] | 0.994 [0.991, 0.997] | 0.862 [0.774, 0.909] | 0.906 [0.835, 0.950] |
| 2 WCN only -> geometry | 0.994 [0.992, 0.997] | 0.900 [0.818, 0.943] | 0.994 [0.992, 0.997] | 0.832 [0.753, 0.877] | 0.902 [0.826, 0.946] |
| 3 XGBoost only -> geometry | 0.993 [0.990, 0.995] | 0.905 [0.829, 0.947] | 0.990 [0.986, 0.993] | 0.888 [0.806, 0.931] | 0.912 [0.845, 0.953] |
| 3b logistic regression -> geometry | 0.764 [0.746, 0.782] | 0.882 [0.809, 0.926] | 0.755 [0.737, 0.775] | 0.854 [0.783, 0.907] | - |
| 4 bootstrap labels -> geometry | 0.993 [0.990, 0.996] | 0.808 [0.669, 0.886] | 0.994 [0.990, 0.996] | 0.731 [0.656, 0.776] | 0.731 [0.656, 0.776] |
| 5 bootstrap labels | 0.991 [0.983, 0.997] | 0.755 [0.604, 0.846] | 0.987 [0.979, 0.993] | 0.634 [0.564, 0.676] | 0.634 [0.564, 0.676] |
| 6a elevation z < level + 0.05 m | 0.984 [0.973, 0.992] | 0.928 [0.868, 0.968] | 0.984 [0.973, 0.992] | 0.928 [0.868, 0.968] | 0.928 [0.868, 0.968] |
| 6b reflectance < Otsu | 0.518 [0.475, 0.558] | 0.741 [0.643, 0.809] | 0.518 [0.475, 0.558] | 0.741 [0.643, 0.809] | 0.741 [0.643, 0.809] |
| 7a WCN+XGB agree, no geometry | 0.996 [0.995, 0.997] | 0.882 [0.800, 0.930] | 0.993 [0.991, 0.995] | 0.829 [0.742, 0.880] | 0.888 [0.807, 0.935] |
| 7b WCN >= 0.5, no geometry | 0.998 [0.997, 0.998] | 0.896 [0.826, 0.939] | 0.997 [0.996, 0.998] | 0.835 [0.749, 0.885] | 0.902 [0.832, 0.945] |
| 7c XGBoost >= 0.5, no geometry | 0.994 [0.992, 0.996] | 0.887 [0.807, 0.934] | 0.991 [0.988, 0.993] | 0.874 [0.790, 0.920] | 0.890 [0.814, 0.936] |
| 8 WCN training labels (v6 -> geometry) | 0.994 [0.991, 0.997] | 0.876 [0.796, 0.923] | 0.992 [0.989, 0.995] | 0.802 [0.721, 0.844] | - |

- Every arm of a column shares one fit and differs only in what reaches the geometry stage. Water-vs-rest scoring, abstention is a miss.
- Inn: hand-drawn development regions, n = 180,394, 199 blocks (agreement with a development set, not a test result). Pielach: Mandlburger matches, n = 26,645, 28 blocks.
- Unified columns: `derive_site_config` with the sheet bootstrap (section 14). The other three are the section 13 fits and the shipped Pielach weights.
- '-': the shipped v6 checkpoint does not load in the library, so the two arms that need the WCN's training labels are absent.
