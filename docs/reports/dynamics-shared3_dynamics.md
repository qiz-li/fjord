# Dynamics: shared3_dynamics

Steps (s, N): 100 s at 8, 100 s at 24, 100 s at 12, 100 s at 32, 100 s at 8.

Steady state: last 50 s of a step. Settling (after a step up) or recovery (after a step down): until the load average stays within 10% of its steady state (at least 0.05) and the 10 s pulled share within 5 pp. Peak deficit: largest shortfall of a 2 s window's plug-in A below the steady A. Flips: tier changes per minute over the steady span. Late: frames not answered by the deadline, in the first 10 s after the step and per 10 s at steady state.

## Mean over repetitions

| Discipline | Policy | Step | N | Dir | Load | Pulled % | A % | Settle/recover s | Peak deficit pp | Flips/min | Late, first 10 s | Late per 10 s, steady | Runs |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fair | int2-mse | 0 | 8 | - | 0.41 | 0.0 | 67.84 | - | 16.70 | 0.0 | 6.0 | 0.4 | 3 |
| fair | int2-mse | 1 | 24 | up | 1.76 | 0.0 | 66.34 | 94 (2 never) | 14.26 | 42.0 | 5.7 | 6.5 | 3 |
| fair | int2-mse | 2 | 12 | down | 0.60 | 0.0 | 67.72 | 96 (1 never) | 6.17 | 0.0 | 2.0 | 0.8 | 3 |
| fair | int2-mse | 3 | 32 | up | 3.51 | 0.0 | 59.00 | 93 (1 never) | 26.69 | 0.0 | 94.3 | 43.1 | 3 |
| fair | int2-mse | 4 | 8 | down | 0.42 | 0.0 | 67.61 | 62 (1 never) | 9.37 | 0.0 | 0.7 | 0.7 | 3 |
| fair | int2-p999 | 0 | 8 | - | 0.30 | 0.0 | 67.65 | - | 16.66 | 0.0 | 6.0 | 0.4 | 3 |
| fair | int2-p999 | 1 | 24 | up | 1.04 | 0.0 | 67.48 | 94 (2 never) | 4.21 | 66.8 | 0.7 | 1.8 | 3 |
| fair | int2-p999 | 2 | 12 | down | 0.44 | 0.0 | 67.54 | 79 (1 never) | 5.21 | 0.0 | 1.3 | 0.8 | 3 |
| fair | int2-p999 | 3 | 32 | up | 1.58 | 0.0 | 67.57 | 94 (1 never) | 3.82 | 43.2 | 1.3 | 2.0 | 3 |
| fair | int2-p999 | 4 | 8 | down | 0.31 | 0.0 | 67.48 | 71 | 6.57 | 0.0 | 0.3 | 0.6 | 3 |
| fair | int4 | 0 | 8 | - | 0.81 | 0.0 | 64.77 | - | 24.32 | 28.0 | 6.0 | 5.3 | 3 |
| fair | int4 | 1 | 24 | up | 10.01 | 0.0 | 5.01 | 96 | 5.01 | 0.0 | 224.7 | 222.7 | 3 |
| fair | int4 | 2 | 12 | down | 1.37 | 0.0 | 59.05 | 98 (2 never) | 31.12 | 53.2 | 4.0 | 17.8 | 3 |
| fair | int4 | 3 | 32 | up | 16.16 | 0.0 | 2.57 | 93 | 2.57 | 0.0 | 307.0 | 308.1 | 3 |
| fair | int4 | 4 | 8 | down | 0.80 | 0.0 | 64.48 | 93 (1 never) | 22.59 | 36.8 | 1.0 | 5.6 | 3 |
| fair | pull | 0 | 8 | - | 0.55 | 36.4 | 68.73 | - | 15.74 | 3.2 | 6.0 | 0.5 | 3 |
| fair | pull | 1 | 24 | up | 2.66 | 34.9 | 66.79 | 100 (2 never) | 15.33 | 36.8 | 3.0 | 6.3 | 3 |
| fair | pull | 2 | 12 | down | 0.84 | 35.6 | 68.51 | 100 (2 never) | 8.35 | 47.2 | 1.7 | 1.1 | 3 |
| fair | pull | 3 | 32 | up | 7.70 | 36.0 | 38.50 | 100 (2 never) | 33.42 | 0.0 | 176.7 | 138.1 | 3 |
| fair | pull | 4 | 8 | down | 0.55 | 39.2 | 68.59 | 99 (1 never) | 11.06 | 0.0 | 1.3 | 0.7 | 3 |
| fair | pull-load | 0 | 8 | - | 0.55 | 36.0 | 68.73 | - | 15.74 | 3.2 | 6.0 | 0.5 | 3 |
| fair | pull-load | 1 | 24 | up | 1.57 | 15.1 | 68.02 | 98 (2 never) | 5.85 | 39.2 | 1.3 | 2.2 | 3 |
| fair | pull-load | 2 | 12 | down | 0.81 | 33.1 | 68.49 | 100 (2 never) | 8.33 | 47.6 | 1.3 | 1.1 | 3 |
| fair | pull-load | 3 | 32 | up | 2.11 | 7.0 | 67.69 | 88 | 6.89 | 138.0 | 6.0 | 2.6 | 3 |
| fair | pull-load | 4 | 8 | down | 0.55 | 39.2 | 68.59 | 99 (1 never) | 9.62 | 0.0 | 0.3 | 0.7 | 3 |
| fifo | int2-mse | 0 | 8 | - | 0.33 | 0.0 | 67.84 | - | 16.70 | 0.0 | 6.0 | 0.4 | 3 |
| fifo | int2-mse | 1 | 24 | up | 0.87 | 0.0 | 67.61 | 4 | 4.17 | 0.0 | 1.0 | 2.0 | 3 |
| fifo | int2-mse | 2 | 12 | down | 0.47 | 0.0 | 67.72 | 5 | 6.17 | 0.0 | 1.7 | 0.8 | 3 |
| fifo | int2-mse | 3 | 32 | up | 1.11 | 0.0 | 66.20 | 3 | 9.74 | 4.8 | 20.7 | 9.3 | 3 |
| fifo | int2-mse | 4 | 8 | down | 0.33 | 0.0 | 67.61 | 25 | 9.37 | 0.0 | 0.7 | 0.7 | 3 |
| fifo | int2-p999 | 0 | 8 | - | 0.27 | 0.0 | 67.65 | - | 16.66 | 0.0 | 6.0 | 0.4 | 3 |
| fifo | int2-p999 | 1 | 24 | up | 0.68 | 0.0 | 67.48 | 4 | 4.21 | 0.0 | 0.7 | 1.8 | 3 |
| fifo | int2-p999 | 2 | 12 | down | 0.38 | 0.0 | 67.54 | 5 | 5.21 | 0.0 | 1.0 | 0.8 | 3 |
| fifo | int2-p999 | 3 | 32 | up | 0.86 | 0.0 | 67.58 | 4 | 3.84 | 0.0 | 1.3 | 1.9 | 3 |
| fifo | int2-p999 | 4 | 8 | down | 0.27 | 0.0 | 67.48 | 5 | 6.57 | 0.0 | 0.3 | 0.6 | 3 |
| fifo | int4 | 0 | 8 | - | 0.53 | 0.0 | 67.77 | - | 15.77 | 0.0 | 6.0 | 1.8 | 3 |
| fifo | int4 | 1 | 24 | up | 5.80 | 0.0 | 5.64 | 100 (2 never) | 5.64 | 0.0 | 209.7 | 220.5 | 3 |
| fifo | int4 | 2 | 12 | down | 0.76 | 0.0 | 67.02 | 13 | 15.02 | 0.0 | 6.7 | 4.0 | 3 |
| fifo | int4 | 3 | 32 | up | 11.21 | 0.0 | 1.69 | 93 | 1.69 | 0.0 | 301.0 | 312.2 | 3 |
| fifo | int4 | 4 | 8 | down | 0.53 | 0.0 | 67.65 | 51 | 9.88 | 0.0 | 1.0 | 1.9 | 3 |
| fifo | pull | 0 | 8 | - | 0.47 | 36.4 | 68.75 | - | 15.76 | 0.8 | 6.0 | 0.5 | 3 |
| fifo | pull | 1 | 24 | up | 1.45 | 34.9 | 68.13 | 99 (1 never) | 7.69 | 16.0 | 1.0 | 2.8 | 3 |
| fifo | pull | 2 | 12 | down | 0.67 | 35.6 | 68.58 | 97 | 8.42 | 4.0 | 1.7 | 1.1 | 3 |
| fifo | pull | 3 | 32 | up | 3.50 | 36.1 | 35.42 | 98 (2 never) | 35.42 | 2.4 | 170.7 | 151.9 | 3 |
| fifo | pull | 4 | 8 | down | 0.48 | 39.2 | 68.59 | 99 | 15.70 | 0.0 | 2.0 | 0.7 | 3 |
| fifo | pull-load | 0 | 8 | - | 0.47 | 36.4 | 68.74 | - | 15.76 | 0.8 | 6.0 | 0.5 | 3 |
| fifo | pull-load | 1 | 24 | up | 1.07 | 20.7 | 68.34 | 89 (1 never) | 4.29 | 127.6 | 1.0 | 1.9 | 3 |
| fifo | pull-load | 2 | 12 | down | 0.67 | 35.4 | 68.57 | 97 | 8.42 | 4.0 | 1.3 | 1.1 | 3 |
| fifo | pull-load | 3 | 32 | up | 1.33 | 16.5 | 68.15 | 90 (1 never) | 5.38 | 2.4 | 3.7 | 2.6 | 3 |
| fifo | pull-load | 4 | 8 | down | 0.48 | 39.2 | 68.59 | 96 | 9.62 | 0.0 | 0.3 | 0.7 | 3 |

## Runs

| Run | Frames sent | Joined to a hub decision |
|---|---:|---:|
| fair__dyn__int2-mse__r0 | 8414 | 8414 |
| fair__dyn__int2-mse__r1 | 8408 | 8408 |
| fair__dyn__int2-mse__r2 | 8416 | 8416 |
| fair__dyn__int2-p999__r0 | 8425 | 8425 |
| fair__dyn__int2-p999__r1 | 8413 | 8413 |
| fair__dyn__int2-p999__r2 | 8429 | 8429 |
| fair__dyn__int4__r0 | 6489 | 6489 |
| fair__dyn__int4__r1 | 6525 | 6525 |
| fair__dyn__int4__r2 | 6469 | 6469 |
| fair__dyn__pull-load__r0 | 8423 | 8423 |
| fair__dyn__pull-load__r1 | 8407 | 8407 |
| fair__dyn__pull-load__r2 | 8416 | 8416 |
| fair__dyn__pull__r0 | 8246 | 8246 |
| fair__dyn__pull__r1 | 8246 | 8246 |
| fair__dyn__pull__r2 | 8226 | 8226 |
| fifo__dyn__int2-mse__r0 | 8420 | 8420 |
| fifo__dyn__int2-mse__r1 | 8413 | 8413 |
| fifo__dyn__int2-mse__r2 | 8422 | 8422 |
| fifo__dyn__int2-p999__r0 | 8425 | 8425 |
| fifo__dyn__int2-p999__r1 | 8416 | 8416 |
| fifo__dyn__int2-p999__r2 | 8432 | 8432 |
| fifo__dyn__int4__r0 | 6812 | 6812 |
| fifo__dyn__int4__r1 | 6818 | 6818 |
| fifo__dyn__int4__r2 | 6815 | 6815 |
| fifo__dyn__pull-load__r0 | 8424 | 8424 |
| fifo__dyn__pull-load__r1 | 8406 | 8406 |
| fifo__dyn__pull-load__r2 | 8416 | 8416 |
| fifo__dyn__pull__r0 | 8315 | 8315 |
| fifo__dyn__pull__r1 | 8326 | 8326 |
| fifo__dyn__pull__r2 | 8311 | 8311 |
