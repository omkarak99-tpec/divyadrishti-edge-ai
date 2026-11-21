# FP32 640x640 on Raspberry Pi 5 Model B Rev 1.1

Mean per occurrence. W = average power during the stage, J = energy per occurrence (Pi 5 PMIC: sum of V*I over SoC rails (excludes USB loads)).

| stage | 1T ms | 1T W | 1T J | 2T ms | 2T W | 2T J | 4T ms | 4T W | 4T J |
|---|---|---|---|---|---|---|---|---|---|
| import | 156.0 | 3.56 | 0.555 | 157.5 | 2.66 | 0.419 | 148.3 | 2.38 | 0.354 |
| load_detector | 189.2 | 3.68 | 0.696 | 191.9 | 3.61 | 0.694 | 194.2 | 3.60 | 0.699 |
| load_classifier | 89.7 | 3.74 | 0.335 | 91.2 | 4.19 | 0.382 | 93.5 | 4.02 | 0.376 |
| warmup | 4140.9 | 3.84 | 15.896 | 2267.0 | 5.57 | 12.624 | 1679.5 | 6.70 | 11.251 |
| decode | 7.0 | 3.49 | 0.024 | 6.9 | 5.05 | 0.035 | 7.1 | 5.64 | 0.040 |
| letterbox | 30.9 | 3.55 | 0.110 | 30.8 | 5.09 | 0.157 | 31.9 | 5.34 | 0.170 |
| detect | 3856.8 | 3.99 | 15.398 | 2143.4 | 5.72 | 12.268 | 1708.4 | 6.96 | 11.893 |
| nms | 0.6 | 3.91 | 0.002 | 0.6 | 5.87 | 0.003 | 0.7 | 6.57 | 0.004 |
| classify | 300.6 | 3.86 | 1.160 | 167.0 | 5.58 | 0.931 | 159.4 | 6.17 | 0.983 |
| draw | 1.4 | 3.71 | 0.005 | 1.5 | 5.27 | 0.008 | 1.6 | 5.55 | 0.009 |
| encode | 5.6 | 3.67 | 0.021 | 5.6 | 5.15 | 0.029 | 6.8 | 5.40 | 0.037 |
| write | 498.1 | 2.23 | 1.111 | 259.4 | 3.12 | 0.808 | 305.0 | 2.54 | 0.775 |

| per run | 1 thread(s) | 2 thread(s) | 4 thread(s) |
|---|---|---|---|
| frame (decode..write), ms | 4701 | 2615 | 2221 |
| frame energy, J | 17.83 | 14.24 | 13.91 |
| startup, s | 4.58 | 2.71 | 2.12 |
| cold event (startup + 5 frames), s | 28.08 | 15.78 | 13.22 |
| cold event energy, J | 106.6 | 85.3 | 82.2 |
| idle power, W | 2.15 | 1.73 | 1.71 |
| temperature start -> max, °C | 54.1 -> 73.2 | 55.5 -> 83.2 | 55.1 -> 86.5 |
| detector first 5 -> last 5 frames, ms | 3859 -> 3856 (-0.1%) | 2135 -> 2159 (+1.1%) | 1580 -> 1878 (+18.9%) |
| throttled during run | 0x0 | 0x8 | 0xe |
| peak RSS, MB | 493 | 493 | 496 |
