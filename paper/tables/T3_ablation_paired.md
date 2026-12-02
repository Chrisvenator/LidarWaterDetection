# T3 (paired). Each arm minus the full pipeline, section 13

| site | arm - arm 1 | delta balanced accuracy [95%] | delta F1 [95%] |
|---|---|---|---|
| Inn, surface bootstrap | 2 WCN only -> geometry | 0.0006 [-0.0002, 0.0019] | 0.0001 [-0.0002, 0.0006] |
| Inn, surface bootstrap | 3 XGBoost only -> geometry | -0.0047 [-0.0060, -0.0034] | -0.0046 [-0.0060, -0.0033] |
| Inn, surface bootstrap | 3b logistic regression -> geometry | -0.2015 [-0.2171, -0.1866] | -0.2388 [-0.2573, -0.2200] |
| Inn, surface bootstrap | 4 bootstrap labels -> geometry | -0.0005 [-0.0025, 0.0017] | -0.0008 [-0.0024, 0.0006] |
| Inn, surface bootstrap | 5 bootstrap labels | -0.0318 [-0.0467, -0.0170] | -0.0074 [-0.0153, -0.0008] |
| Inn, surface bootstrap | 6a elevation z < level + 0.05 m | -0.0439 [-0.0805, -0.0182] | -0.0102 [-0.0205, -0.0018] |
| Inn, surface bootstrap | 6b reflectance < Otsu | -0.5344 [-0.6070, -0.4460] | -0.4762 [-0.5189, -0.4355] |
| Inn, surface bootstrap | 7a WCN+XGB agree, no geometry | -0.0025 [-0.0052, 0.0004] | -0.0012 [-0.0037, 0.0015] |
| Inn, surface bootstrap | 7b WCN >= 0.5, no geometry | 0.0008 [-0.0018, 0.0035] | 0.0030 [0.0007, 0.0055] |
| Inn, surface bootstrap | 7c XGBoost >= 0.5, no geometry | -0.0107 [-0.0146, -0.0070] | -0.0035 [-0.0064, -0.0006] |
| Inn, surface bootstrap | 8 WCN training labels (v6 -> geometry) | -0.0016 [-0.0029, 0.0002] | -0.0021 [-0.0030, -0.0012] |
| Pielach, z-bands | 2 WCN only -> geometry | -0.0203 [-0.0270, -0.0116] | -0.0302 [-0.0383, -0.0181] |
| Pielach, z-bands | 3 XGBoost only -> geometry | 0.0144 [-0.0053, 0.0346] | 0.0262 [0.0086, 0.0479] |
| Pielach, z-bands | 3b logistic regression -> geometry | -0.0100 [-0.0540, 0.0301] | -0.0081 [-0.0615, 0.0481] |
| Pielach, z-bands | 4 bootstrap labels -> geometry | -0.0855 [-0.1065, -0.0592] | -0.1310 [-0.1610, -0.0975] |
| Pielach, z-bands | 5 bootstrap labels | -0.1285 [-0.1653, -0.0856] | -0.2281 [-0.2645, -0.1858] |
| Pielach, z-bands | 6a elevation z < level + 0.05 m | 0.0035 [-0.0680, 0.0765] | 0.0654 [0.0256, 0.1230] |
| Pielach, z-bands | 6b reflectance < Otsu | -0.1185 [-0.1892, -0.0541] | -0.1215 [-0.1758, -0.0537] |
| Pielach, z-bands | 7a WCN+XGB agree, no geometry | -0.0221 [-0.0636, 0.0165] | -0.0337 [-0.0833, 0.0128] |
| Pielach, z-bands | 7b WCN >= 0.5, no geometry | -0.0179 [-0.0571, 0.0196] | -0.0273 [-0.0743, 0.0179] |
| Pielach, z-bands | 7c XGBoost >= 0.5, no geometry | -0.0022 [-0.0466, 0.0383] | 0.0114 [-0.0329, 0.0527] |
| Pielach, z-bands | 8 WCN training labels (v6 -> geometry) | -0.0390 [-0.0534, -0.0221] | -0.0606 [-0.0758, -0.0397] |

- Same fit, same labelled points, same block draws. Seed 42.
