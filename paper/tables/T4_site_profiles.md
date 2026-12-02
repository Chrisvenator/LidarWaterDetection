# T4. Site profiles measured by derive_site_config

| measured | Pielach | Inn |
|---|---|---|
| points | 234,024 | 230,559 |
| water level, densest 0.1 m z-bin (m) | 260.29 | 380.76 |
| z shift against Pielach defaults (m) | -0.002 | +120.473 |
| reflectance p5 (dB) | -28.6 | -17.0 |
| reflectance p50 (dB) | -22.3 | -4.7 |
| reflectance p95 (dB) | -12.3 | 5.6 |
| reflectance shift against Pielach defaults (dB) | -0.001 | +14.070 |
| energy in the first 200 samples of a record (median share) | 1.000 | 0.080 |
| waveform grid origin | first_sample | first_return |
| full-record digitisation (noise gate on) | False | True |
| compact-waveform (energy) gate | 0.845 | 0.294 |
| points > 3 m above ground (share) | 0.461 | 0.013 |
| bed reconstruction under canopy | True | False |
| bootstrap selected | sheet | sheet |
| WCN scalar features | 12 | 12 |

- Measured on the raw clouds by `lidarwater.site.derive_site_config`; no labels, no fit.
- Shifts are relative to the constants the library defaults were tuned with (Pielach, 260.29 m and the -15 dB gate).
