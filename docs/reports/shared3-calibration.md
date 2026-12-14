# Shared3 rules: calibration and power (synthetic nights)

200 simulations per scenario, 1000 bootstrap resamples each, seed 0; 51.2 min. Noise: the `shared3_rehearsal` shared3 runs, block patterns matched by discipline, policy and N. Truth curves: `shared3-prediction.json` timing shares on the dev tables. One-sided lower bounds: H2a at the 2.5th percentile, H2c at the 2.5th (also scored at 1, 0.5; see below).

A rule passes when its status is clear (H1) or pass/clear (H2a-c). At a boundary the pass share is the type-I rate and should be at most 2.5%; with the predicted effects it is the power. +- is the 95% Monte Carlo half-width.

## Type-I rate at each rule's boundary

| Scenario | Discipline | Rule | Truth | Pass % | +- | Statuses | Within 2.5% |
|---|---|---|---|---:|---:|---|---|
| h1 | fifo | capacity | C(int4) 8.96, C(pull-load) 11.96 | 3.5 | 2.5 | clear 7, fail 92, inconclusive 101 | within MC error |
| h1 | fifo | controller | H2c gap +1.00 pp | 3.0 | 2.4 | fail 194, pass 6 | within MC error |
| h1 | fair | capacity | C(int4) 7.49, C(pull-load) 10.49 | 4.0 | 2.7 | clear 8, fail 88, inconclusive 104 | within MC error |
| h1 | fair | controller | H2c gap +1.00 pp | 3.5 | 2.5 | fail 193, pass 7 | within MC error |
| h2a | fifo | floor | worst gain -1.00 pp | 0.0 | 0.0 | fail 200 | yes |
| h2a | fifo | controller | H2c gap +1.00 pp | 2.5 | 2.2 | fail 195, pass 5 | yes |
| h2a | fair | floor | worst gain -1.00 pp | 0.0 | 0.0 | fail 200 | yes |
| h2a | fair | controller | H2c gap +1.00 pp | 4.5 | 2.9 | fail 191, pass 9 | within MC error |
| h2b | fifo | mean_gain | mean gain +0.00 pp | 2.0 | 1.9 | fail 196, pass 4 | yes |
| h2b | fifo | controller | H2c gap +1.00 pp | 2.0 | 1.9 | fail 196, pass 4 | yes |
| h2b | fair | mean_gain | mean gain -0.00 pp | 1.5 | 1.7 | fail 197, pass 3 | yes |
| h2b | fair | controller | H2c gap +1.00 pp | 3.5 | 2.5 | fail 193, pass 7 | within MC error |
| all three | fifo | controller | A(pull-load) - A(pull) at 32 = +1.00 pp | 2.5 | 1.2 | fail 585, pass 15 | yes |
| all three | fair | controller | A(pull-load) - A(pull) at 32 = +1.00 pp | 3.8 | 1.5 | fail 577, pass 23 | within MC error |

## H2c type-I by lower-bound percentile

Same synthetic nights and bootstrap seeds at every percentile; truth A(pull-load) - A(pull) at 32 = +1.00 pp.

| Scenario | Discipline | Percentile | Pass % | +- | Statuses | Within 2.5% |
|---|---|---:|---:|---:|---|---|
| h1 | fifo | 2.5 | 3.0 | 2.4 | fail 194, pass 6 | within MC error |
| h2a | fifo | 2.5 | 2.5 | 2.2 | fail 195, pass 5 | yes |
| h2b | fifo | 2.5 | 2.0 | 1.9 | fail 196, pass 4 | yes |
| all three | fifo | 2.5 | 2.5 | 1.2 | fail 585, pass 15 | yes |
| h1 | fifo | 1 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| h2a | fifo | 1 | 2.0 | 1.9 | fail 196, pass 4 | yes |
| h2b | fifo | 1 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| all three | fifo | 1 | 1.0 | 0.8 | fail 594, pass 6 | yes |
| h1 | fifo | 0.5 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| h2a | fifo | 0.5 | 1.0 | 1.4 | fail 198, pass 2 | yes |
| h2b | fifo | 0.5 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| all three | fifo | 0.5 | 0.7 | 0.7 | fail 596, pass 4 | yes |
| h1 | fair | 2.5 | 3.5 | 2.5 | fail 193, pass 7 | within MC error |
| h2a | fair | 2.5 | 4.5 | 2.9 | fail 191, pass 9 | within MC error |
| h2b | fair | 2.5 | 3.5 | 2.5 | fail 193, pass 7 | within MC error |
| all three | fair | 2.5 | 3.8 | 1.5 | fail 577, pass 23 | within MC error |
| h1 | fair | 1 | 3.0 | 2.4 | fail 194, pass 6 | within MC error |
| h2a | fair | 1 | 1.0 | 1.4 | fail 198, pass 2 | yes |
| h2b | fair | 1 | 2.0 | 1.9 | fail 196, pass 4 | yes |
| all three | fair | 1 | 2.0 | 1.1 | fail 588, pass 12 | yes |
| h1 | fair | 0.5 | 1.0 | 1.4 | fail 198, pass 2 | yes |
| h2a | fair | 0.5 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| h2b | fair | 0.5 | 0.5 | 1.0 | fail 199, pass 1 | yes |
| all three | fair | 0.5 | 0.7 | 0.7 | fail 596, pass 4 | yes |

## Power at the predicted effects

| Discipline | Truth | H1 clear % | H2a % | H2b % | H2c % | Supported % |
|---|---|---:|---:|---:|---:|---:|
| fifo | C(int4) 9.0, C(pull-load) 25.2, worst gain +0.11 pp, mean gain +0.69 pp, H2c +26.18 pp | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| fair | C(int4) 7.5, C(pull-load) 19.8, worst gain -0.12 pp, mean gain +0.55 pp, H2c +30.45 pp | 100.0 | 84.0 | 99.5 | 100.0 | 83.5 |

## Notes

- Frames made late or ideal are independent within a block, so a large shift from the source cell's level slightly understates block-level correlation; the source cell is chosen to keep that shift small.
- The truth uses the dev tables; each simulation scores against an image-resampled copy of them.
- Simulations at the boundary hold every other rule at its predicted value, except H2c, which is at its boundary in all three boundary scenarios.
- Noise fallbacks (no measured cell of that discipline, policy and N): 92:
  - fifo int2-mse N=4: int2-mse N=8
  - fifo int2-mse N=6: int2-mse N=8
  - fifo int2-mse N=10: int2-mse N=8
  - fifo int2-mse N=12: int2-mse N=16
  - fifo int2-mse N=14: int2-mse N=16
  - fifo int2-mse N=20: int2-mse N=16
  - fifo int2-mse N=24: int2-mse N=32
  - fifo int2-mse N=28: int2-mse N=32
  - fifo int2-p999 N=4: int2-p999 N=32
  - fifo int2-p999 N=6: int2-p999 N=32
  - fifo int2-p999 N=8: int2-p999 N=32
  - fifo int2-p999 N=10: int2-p999 N=32
  - fifo int2-p999 N=12: int2-p999 N=32
  - fifo int2-p999 N=14: int2-p999 N=32
  - fifo int2-p999 N=16: int2-p999 N=32
  - fifo int2-p999 N=20: int2-p999 N=32
  - fifo int2-p999 N=24: int2-p999 N=32
  - fifo int2-p999 N=28: int2-p999 N=32
  - fifo int4 N=4: int4 N=8
  - fifo int4 N=6: int4 N=8
  - fifo int4 N=10: int4 N=8
  - fifo int4 N=12: int4 N=16
  - fifo int4 N=14: int4 N=16
  - fifo int4 N=20: int4 N=16
  - fifo int4 N=24: int4 N=32
  - fifo int4 N=28: int4 N=32
  - fifo pull N=4: pull N=32
  - fifo pull N=6: pull N=32
  - fifo pull N=8: pull N=32
  - fifo pull N=10: pull N=32
  - fifo pull N=12: pull N=32
  - fifo pull N=14: pull N=32
  - fifo pull N=16: pull N=32
  - fifo pull N=20: pull N=32
  - fifo pull N=24: pull N=32
  - fifo pull N=28: pull N=32
  - fifo pull-load N=4: pull-load N=8
  - fifo pull-load N=6: pull-load N=8
  - fifo pull-load N=10: pull-load N=8
  - fifo pull-load N=12: pull-load N=16
  - fifo pull-load N=14: pull-load N=16
  - fifo pull-load N=20: pull-load N=16
  - fifo pull-load N=24: pull-load N=32
  - fifo pull-load N=28: pull-load N=32
  - fifo int4 N=5: int4 N=8
  - fifo int4 N=7: int4 N=8
  - fair int2-mse N=4: int2-mse N=8
  - fair int2-mse N=6: int2-mse N=8
  - fair int2-mse N=10: int2-mse N=8
  - fair int2-mse N=12: int2-mse N=16
  - fair int2-mse N=14: int2-mse N=16
  - fair int2-mse N=20: int2-mse N=16
  - fair int2-mse N=24: int2-mse N=32
  - fair int2-mse N=28: int2-mse N=32
  - fair int2-p999 N=4: int2-p999 N=32
  - fair int2-p999 N=6: int2-p999 N=32
  - fair int2-p999 N=8: int2-p999 N=32
  - fair int2-p999 N=10: int2-p999 N=32
  - fair int2-p999 N=12: int2-p999 N=32
  - fair int2-p999 N=14: int2-p999 N=32
  - fair int2-p999 N=16: int2-p999 N=32
  - fair int2-p999 N=20: int2-p999 N=32
  - fair int2-p999 N=24: int2-p999 N=32
  - fair int2-p999 N=28: int2-p999 N=32
  - fair int4 N=4: int4 N=8
  - fair int4 N=6: int4 N=8
  - fair int4 N=10: int4 N=8
  - fair int4 N=12: int4 N=16
  - fair int4 N=14: int4 N=16
  - fair int4 N=20: int4 N=16
  - fair int4 N=24: int4 N=32
  - fair int4 N=28: int4 N=32
  - fair pull N=4: pull N=32
  - fair pull N=6: pull N=32
  - fair pull N=8: pull N=32
  - fair pull N=10: pull N=32
  - fair pull N=12: pull N=32
  - fair pull N=14: pull N=32
  - fair pull N=16: pull N=32
  - fair pull N=20: pull N=32
  - fair pull N=24: pull N=32
  - fair pull N=28: pull N=32
  - fair pull-load N=4: pull-load N=8
  - fair pull-load N=6: pull-load N=8
  - fair pull-load N=10: pull-load N=8
  - fair pull-load N=12: pull-load N=16
  - fair pull-load N=14: pull-load N=16
  - fair pull-load N=20: pull-load N=16
  - fair pull-load N=24: pull-load N=32
  - fair pull-load N=28: pull-load N=32
  - fair int4 N=5: int4 N=8
  - fair int4 N=7: int4 N=8
