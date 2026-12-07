# Verified aggregate tables

All values derive from evidence_ledger.json. Tables have different cohorts and endpoints; read RESEARCH_OVERVIEW.md before comparing rows.

## STAGE1_TABLE

| Model | Source-unit NLL (lower) | Joint energy score (lower) |
|---|---:|---:|
| World-AR2 (linear statistical baseline) | -6.35476 | 0.008351 |
| GRU-MDN V1.2 | -7.45205 | 0.006213 |
| GRU-MDN V1.3 | -7.60711 | 0.005928 |

## GOAL_TABLE

| Version / role | Spatial success | Terminal three-window speed success | Joint success |
|---|---:|---:|---:|
| CE1 continuous speed executor | 5.36% | 23.49% | 2.54% |
| T2-S1 spatial branch | 56.28% | 17.02% | 12.27% |
| T2-J1 main joint organizer | 86.28% | 26.69% | 24.67% |
| T2-J1 time-executor composition diagnostic | 25.00% | 42.28% | 12.78% |
| T2-J2 local joint executor | 89.77% | 25.70% | 24.41% |

## RECOVERY_TABLE

| Candidate | Spatial success | Legacy terminal speed | Legacy joint success | Frozen gates passed |
|---|---:|---:|---:|---:|
| EVENT_IID learned baseline | 90.34% | 26.96% | 25.67% | Reference |
| MCL2 FULL_FIT | 32.51% | 17.95% | 7.03% | 14/24 |
| MCL3-L FLEX_SELECTIVE | 61.49% | 21.96% | 14.55% | 14/24 |
| MCL4 DENSE | 69.23% | 24.11% | 17.92% | 19/24 |
| MCL5 POSITION | 100.00% | 24.41% | 24.41% | 21/24 |
| MCL6 EARLY | 99.94% | 15.46% | 15.46% | 17/24 |

## ABLATION_TABLE

| MCL7 inner arm | Original joint (path-consistent) | Supported external joint | Local 12D NLL (lower) |
|---|---:|---:|---:|
| HORIZON_POSITION | 23.30% | 2.99% | -45.2215 |
| HORIZON_JOINT | 96.45% | 81.06% | -26.3954 |
| HORIZON_VALID | 99.15% | 93.66% | -26.9217 |
| HORIZON_VALID_UNPOOLED | 99.57% | 96.51% | -32.3663 |
| HORIZON_VALID_NOFEEDBACK | 99.57% | 93.63% | -27.8390 |

## RETURN_TABLE

| Full 8.4 s JOINT_RETURN, strict n=18 | MCL4 DENSE | MCL7 | MCL8 |
|---|---:|---:|---:|
| Normalized jerk-excess burden | 0.002519 [0.001267, 0.004062] | 0.064274 [0.036053, 0.093796] | 0.001542 [0.000564, 0.002797] |
| Complete return success | 40.49% [31.44, 50.30] | 96.18% [94.50, 97.76] | 89.12% [86.09, 92.10] |

## LONG_TABLE

| Saved continuous test | Paths | Participants | All tasks jointly successful | Evidence role |
|---|---:|---:|---:|---|
| 36 s | 352 | 22 | 73.86% | Descriptive development |
| 60 s dynamic requests | 352 | 22 | 64.20% | Descriptive development |
| 120 s stress | 64 | 4 | 46.88% | Unsupported small cohort |
