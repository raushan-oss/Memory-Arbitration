# Simulation Results Summary

## Experimental Setup
- **Seeds per configuration:** 3
- **Scenarios evaluated:** alibaba, correlated_spikes, drift, flash_crowd, leaking_tenant, steady
- **Oversubscription levels (node RAM / sum of tenant peaks):** 100%, 80%, 60%
- **Alibaba trace present locally:** Yes
- **Trained Alibaba LightGBM model present:** Yes

## Key Findings at 80% Oversubscription (Moderate Contention)

| Scenario | Policy | Total Kills (mean ± 95% CI) | Gold SLA Viol (min) | Total SLA Viol (min) | Mean Util | Jain Fairness |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| alibaba | arbiter+ewma | 4232.0 ± 1125.8 | 0.7 | 13511.3 | 0.907 | 0.8970 |
| alibaba | arbiter+lastvalue | 4201.7 ± 1060.7 | 0.3 | 12777.3 | 0.856 | 0.8464 |
| alibaba | arbiter+lgbm | 4150.7 ± 1225.8 | 25.3 | 14225.7 | 0.899 | 0.9019 |
| alibaba | arbiter+seasonal | 4201.7 ± 1060.7 | 0.3 | 12777.3 | 0.856 | 0.8464 |
| alibaba | percentile | 5549.3 ± 2870.1 | 5147.3 | 25854.7 | 0.980 | 0.9102 |
| alibaba | reactive | 2814.0 ± 1939.3 | 530.0 | 8616.7 | 0.895 | 0.8992 |
| alibaba | static | 4209.0 ± 4174.4 | 2377.7 | 18285.7 | 0.904 | 0.9461 |
| correlated_spikes | arbiter+ewma | 249.0 ± 261.2 | 40.3 | 990.0 | 0.844 | 0.9982 |
| correlated_spikes | arbiter+lastvalue | 89.0 ± 127.2 | 39.3 | 712.3 | 0.848 | 0.9998 |
| correlated_spikes | arbiter+lgbm | 401.3 ± 477.3 | 35.3 | 3427.3 | 0.840 | 0.9990 |
| correlated_spikes | arbiter+seasonal | 89.0 ± 127.2 | 39.3 | 712.3 | 0.848 | 0.9998 |
| correlated_spikes | percentile | 56.7 ± 6.3 | 228.3 | 1110.0 | 0.850 | 1.0000 |
| correlated_spikes | reactive | 103.7 ± 205.8 | 116.0 | 704.0 | 0.848 | 0.9995 |
| correlated_spikes | static | 1847.0 ± 148.8 | 5760.0 | 8428.0 | 0.734 | 0.9736 |
| drift | arbiter+ewma | 3630.7 ± 216.3 | 1.0 | 13859.3 | 0.908 | 0.9174 |
| drift | arbiter+lastvalue | 3503.3 ± 201.9 | 2.7 | 13394.7 | 0.899 | 0.8904 |
| drift | arbiter+lgbm | 3626.3 ± 193.5 | 8.3 | 17176.7 | 0.907 | 0.9096 |
| drift | arbiter+seasonal | 3503.3 ± 201.9 | 2.7 | 13394.7 | 0.899 | 0.8904 |
| drift | percentile | 1998.3 ± 762.9 | 3509.3 | 17112.0 | 0.987 | 0.9765 |
| drift | reactive | 1089.0 ± 516.3 | 2757.3 | 6991.3 | 0.914 | 0.9630 |
| drift | static | 2702.7 ± 285.7 | 5760.0 | 12728.3 | 0.811 | 0.9545 |
| flash_crowd | arbiter+ewma | 729.3 ± 388.3 | 17.7 | 2901.7 | 0.864 | 0.9919 |
| flash_crowd | arbiter+lastvalue | 228.0 ± 175.8 | 7.7 | 3050.7 | 0.877 | 0.9990 |
| flash_crowd | arbiter+lgbm | 986.3 ± 283.7 | 9.0 | 7316.7 | 0.859 | 0.9951 |
| flash_crowd | arbiter+seasonal | 228.0 ± 175.8 | 7.7 | 3050.7 | 0.877 | 0.9990 |
| flash_crowd | percentile | 25.7 ± 27.4 | 79.7 | 418.7 | 0.883 | 1.0000 |
| flash_crowd | reactive | 127.0 ± 275.3 | 360.0 | 2153.0 | 0.879 | 0.9994 |
| flash_crowd | static | 2057.7 ± 187.8 | 5760.0 | 9271.3 | 0.748 | 0.9700 |
| leaking_tenant | arbiter+ewma | 2227.3 ± 619.9 | 1.7 | 9391.3 | 0.896 | 0.9365 |
| leaking_tenant | arbiter+lastvalue | 1931.7 ± 112.0 | 3.3 | 9952.0 | 0.904 | 0.9442 |
| leaking_tenant | arbiter+lgbm | 2824.7 ± 335.7 | 5.7 | 12895.3 | 0.887 | 0.9338 |
| leaking_tenant | arbiter+seasonal | 1931.7 ± 112.0 | 3.3 | 9952.0 | 0.904 | 0.9442 |
| leaking_tenant | percentile | 886.7 ± 252.5 | 2105.0 | 11121.3 | 0.961 | 0.9796 |
| leaking_tenant | reactive | 612.0 ± 172.3 | 1588.0 | 10037.7 | 0.951 | 0.9704 |
| leaking_tenant | static | 2960.7 ± 132.0 | 5760.0 | 12460.0 | 0.784 | 0.9565 |
| steady | arbiter+ewma | 3772.3 ± 145.8 | 1.7 | 14359.3 | 0.910 | 0.9160 |
| steady | arbiter+lastvalue | 3605.7 ± 198.7 | 4.7 | 13817.3 | 0.900 | 0.8866 |
| steady | arbiter+lgbm | 3699.7 ± 71.8 | 4.7 | 17609.0 | 0.908 | 0.9101 |
| steady | arbiter+seasonal | 3605.7 ± 198.7 | 4.7 | 13817.3 | 0.900 | 0.8866 |
| steady | percentile | 2180.7 ± 713.4 | 3542.7 | 17829.0 | 0.988 | 0.9758 |
| steady | reactive | 1144.3 ± 747.9 | 2474.0 | 7081.0 | 0.914 | 0.9593 |
| steady | static | 2786.7 ± 221.9 | 5760.0 | 13123.0 | 0.814 | 0.9553 |

## Where the Forecast-Guided Arbiter Helps
- **alibaba (80% RAM):** `arbiter+lastvalue` reduced Gold SLA-violation minutes to **0.3** min vs. **2377.7** min under `static` (and vs. **530.0** min under `reactive`, **5147.3** min under `percentile`).
- **correlated_spikes (80% RAM):** `arbiter+lgbm` reduced Gold SLA-violation minutes to **35.3** min vs. **5760.0** min under `static` (and vs. **116.0** min under `reactive`, **228.3** min under `percentile`).
- **drift (80% RAM):** `arbiter+ewma` reduced Gold SLA-violation minutes to **1.0** min vs. **5760.0** min under `static` (and vs. **2757.3** min under `reactive`, **3509.3** min under `percentile`).
- **flash_crowd (80% RAM):** `arbiter+lastvalue` reduced Gold SLA-violation minutes to **7.7** min vs. **5760.0** min under `static` (and vs. **360.0** min under `reactive`, **79.7** min under `percentile`).
- **leaking_tenant (80% RAM):** `arbiter+ewma` reduced Gold SLA-violation minutes to **1.7** min vs. **5760.0** min under `static` (and vs. **1588.0** min under `reactive`, **2105.0** min under `percentile`).
- **steady (80% RAM):** `arbiter+ewma` reduced Gold SLA-violation minutes to **1.7** min vs. **5760.0** min under `static` (and vs. **2474.0** min under `reactive`, **3542.7** min under `percentile`).
- **Zero kills at 100% peak-sum RAM:** achieved by correlated_spikes/arbiter+ewma, drift/arbiter+ewma, drift/arbiter+lastvalue, drift/arbiter+seasonal, flash_crowd/arbiter+ewma, flash_crowd/arbiter+lastvalue, flash_crowd/arbiter+seasonal, leaking_tenant/arbiter+ewma, leaking_tenant/arbiter+lastvalue, leaking_tenant/arbiter+seasonal, steady/arbiter+ewma, steady/arbiter+lastvalue, steady/arbiter+seasonal.

## Where the Arbiter Loses or Trades Off
- **alibaba (80% RAM):** `reactive` had lower total SLA-violation minutes (8616.7 min) than `arbiter+lgbm` (14225.7 min), because strict Gold guarantee reservation shifts contention onto Silver and Bronze tenants.
- **correlated_spikes (80% RAM):** `reactive` had lower total SLA-violation minutes (704.0 min) than `arbiter+lgbm` (3427.3 min), because strict Gold guarantee reservation shifts contention onto Silver and Bronze tenants.
- **drift (80% RAM):** `reactive` had lower total SLA-violation minutes (6991.3 min) than `arbiter+lgbm` (17176.7 min), because strict Gold guarantee reservation shifts contention onto Silver and Bronze tenants.
- **flash_crowd (80% RAM):** `percentile` had lower total SLA-violation minutes (418.7 min) than `arbiter+lgbm` (7316.7 min), because strict Gold guarantee reservation shifts contention onto Silver and Bronze tenants.
- **steady (80% RAM):** `reactive` had lower total SLA-violation minutes (7081.0 min) than `arbiter+lgbm` (17609.0 min), because strict Gold guarantee reservation shifts contention onto Silver and Bronze tenants.
- **Heavy oversubscription (60% RAM):** Tiered prioritization intentionally creates asymmetric service ratios across tiers; lowest Jain fairness at 60% RAM was 0.7594 (`arbiter+lgbm` on `alibaba`).

## Packing Density (Max Tenants per Node)

| Policy | Max Tenants | Violation Min/Tenant at Max | Exceeded At |
| --- | ---: | ---: | ---: |
| static | 12 | 3.28 | 14 |
| reactive | 20 | 4.13 | 22 |
| percentile | 22 | 7.42 | 24 |
| arbiter+lastvalue | 20 | 0.87 | 22 |
| arbiter+ewma | 20 | 2.63 | 22 |
| arbiter+seasonal | 20 | 0.87 | 22 |
| arbiter+lgbm | 16 | 4.62 | 18 |

## Forecaster Accuracy

| Forecaster | MAE | RMSE | Pinball Loss (q=0.9) | Under-Prediction Rate |
| --- | ---: | ---: | ---: | ---: |
| last_value | 0.68 | 2.42 | 0.55 | 37.60% |
| ewma | 0.79 | 2.41 | 0.60 | 77.16% |
| seasonal_naive | 11.67 | 48.18 | 6.85 | 40.42% |
| lgbm_p90 | 1.11 | 4.57 | 0.16 | 9.43% |
| last_value | 0.82 | 3.04 | 0.66 | 40.98% |
| ewma | 0.97 | 3.32 | 0.74 | 78.01% |
| seasonal_naive | 8.84 | 24.69 | 4.50 | 40.56% |
| lgbm_p90 | 1.23 | 6.82 | 0.17 | 9.51% |

## Limitations of This Simulation Study
- Discrete 1-minute time steps ignore sub-minute allocation bursts and kernel page-fault latency.
- Memory demand is modeled exogenously without CPU/I/O coupling or swap/page-cache dynamics.
- Reclaim delay is modeled as a fixed step lag rather than pressure-dependent kswapd reclamation.
- Results here reflect the configured run horizon and seed count; when real Alibaba traces are absent, LightGBM uses a synthetic fallback model.
