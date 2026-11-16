# T3. What each stage contributes (balanced_accuracy, seed 42)

| arm | Inn, unified | Pielach, unified | Inn, surface bootstrap (s. 13) | Pielach, z-bands (s. 13) | Pielach, shipped weights (s. 13) |
|---|---|---|---|---|---|
| 1 full pipeline (WCN+XGB -> geometry) | 0.994 [0.991, 0.996] | 0.879 [0.808, 0.934] | 0.994 [0.991, 0.996] | 0.850 [0.783, 0.902] | 0.868 [0.783, 0.930] |
| 2 WCN only -> geometry | 0.994 [0.991, 0.997] | 0.878 [0.807, 0.933] | 0.994 [0.992, 0.997] | 0.830 [0.769, 0.878] | 0.869 [0.788, 0.929] |
| 3 XGBoost only -> geometry | 0.992 [0.989, 0.995] | 0.878 [0.804, 0.937] | 0.989 [0.986, 0.992] | 0.864 [0.791, 0.921] | 0.872 [0.787, 0.937] |
| 3b logistic regression -> geometry | 0.798 [0.782, 0.813] | 0.850 [0.769, 0.912] | 0.792 [0.775, 0.807] | 0.840 [0.778, 0.899] | - |
| 4 bootstrap labels -> geometry | 0.993 [0.990, 0.996] | 0.820 [0.730, 0.886] | 0.993 [0.990, 0.996] | 0.764 [0.713, 0.806] | 0.764 [0.713, 0.806] |
| 5 bootstrap labels | 0.975 [0.958, 0.989] | 0.779 [0.700, 0.842] | 0.962 [0.947, 0.976] | 0.721 [0.684, 0.751] | 0.721 [0.684, 0.751] |
| 6a elevation z < level + 0.05 m | 0.950 [0.913, 0.976] | 0.853 [0.741, 0.942] | 0.950 [0.913, 0.976] | 0.853 [0.741, 0.942] | 0.853 [0.741, 0.942] |
| 6b reflectance < Otsu | 0.459 [0.387, 0.548] | 0.731 [0.649, 0.798] | 0.459 [0.387, 0.548] | 0.731 [0.649, 0.798] | 0.731 [0.649, 0.798] |
| 7a WCN+XGB agree, no geometry | 0.994 [0.992, 0.995] | 0.861 [0.785, 0.918] | 0.991 [0.989, 0.993] | 0.828 [0.760, 0.878] | 0.860 [0.778, 0.920] |
| 7b WCN >= 0.5, no geometry | 0.994 [0.992, 0.995] | 0.871 [0.797, 0.926] | 0.995 [0.993, 0.996] | 0.832 [0.764, 0.883] | 0.871 [0.790, 0.929] |
| 7c XGBoost >= 0.5, no geometry | 0.987 [0.984, 0.990] | 0.857 [0.780, 0.914] | 0.983 [0.980, 0.986] | 0.848 [0.775, 0.902] | 0.848 [0.766, 0.910] |
| 8 WCN training labels (v6 -> geometry) | 0.994 [0.991, 0.996] | 0.862 [0.800, 0.912] | 0.992 [0.989, 0.995] | 0.811 [0.753, 0.855] | - |

- Every arm of a column shares one fit and differs only in what reaches the geometry stage. Water-vs-rest scoring, abstention is a miss.
- Inn: hand-drawn development regions, n = 180,394, 199 blocks (agreement with a development set, not a test result). Pielach: Mandlburger matches, n = 26,645, 28 blocks.
- Unified columns: `derive_site_config` with the sheet bootstrap (section 14). The other three are the section 13 fits and the shipped Pielach weights.
- '-': the shipped v6 checkpoint does not load in the library, so the two arms that need the WCN's training labels are absent.
