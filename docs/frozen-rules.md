# Frozen rules for the shared-uplink experiment (`shared3`)

Frozen on 2026-12-06, before the first confirmatory night. The rules, parameters, prediction and hashes below have not changed since. The policy names in the next paragraph and the last section, on checking the hashes, were added when this file was published. Later changes to the analysis are listed in [`reports/deviations-shared3.md`](reports/deviations-shared3.md).

Policy names used below: `int4` is fixed 4-bit, `pull` is refinement without load control, `pull-load` is refinement with hub load control, `adaptive` is the bit-width switching baseline. FAIR is per-sensor fair queueing (SFQ).

## Rules (per discipline, FIFO and FAIR separately; test-set accuracy)

- **Capacity:** the N where the deficit against offline INT4, made non-decreasing in N, crosses **0.5 pp** (linear interpolation).
- **H1:** C(pull-load) ≥ 1.25 × C(int4) and ≥ C(int4) + 3.
  - Clear in ≥ 97.5% of resamples; inconclusive on the point estimate only; void if C(int4) < 4.
- **H2a:** at every N, the one-sided lower bound (**2.5th percentile**) of A(pull-load) − best fixed is ≥ −1.0 pp.
- **H2b:** the 97.5% lower bound of the mean gain over the grid is > 0.
- **H2c:** A(pull-load) − A(pull) at N = 32 (else 28, else void) has its lower bound at the **1st percentile** ≥ 1.0 pp.
- **Outcome:**
  - supported: H1 clear and H2a–c all pass;
  - inconclusive: H1 passes on the point estimate only and H2a–c all pass;
  - otherwise not supported, naming what failed.
  - The headline needs both disciplines (an intersection-union test).
- **Bootstrap:**
  - 10,000 resamples, seed 0; images resampled once per resample;
  - 16 (night, block) units resampled within each night, copies sharing units;
  - if a pass share is within 0.5 pp of 97.5%, rerun with 50,000;
  - the two-stage bootstrap is a sensitivity.
- **Fidelity (TOST, not part of the verdict):** real minus replay on-time share, block-paired, pooled; ±0.5 pp, 90% interval. Tail P(t_first > 450 ms) within ±1.0 pp.
- **Validity:** the per-run checks in `fjord/uplink_check.py` (clock sync, late ticks, shaper counters against hub bytes, routes, process exit codes, complete frame logs). Verdicts are hashed before scoring. An invalid run gets one re-run at the end of the night and one more on the spare night.
- **Sensitivities:** test-inversion capacity bound; two-stage bootstrap; capacity histogram; dev-table scoring; real-only; correlated slowdowns dropped.

## Frozen parameters

- **Adaptive baseline:** θ = **420 ms**, chosen on C(adaptive) at 0.5 pp ([`reports/shared3-theta.md`](reports/shared3-theta.md)).
- **Replay offsets (ms):** first 1.02, int2-mse 1.06, int4 0.84, jpeg75 1.43, jpeg90 1.20, refine 0.15.
- **Testbed:**
  - 5 Mbit/s htb, netem 10 ms, buffer 170 packets;
  - FIFO pfifo; FAIR sfq (depth 127, quantum 1514, perturb 0, keyed on the source port);
  - 2 real sensors (`fjord2`, `fjord3`) plus replayed sensors on the router (`fjord`).
- **Nights:**
  - three confirmatory nights: `experiments/shared3.json` with REP = 0, 1, 2; 184 runs, about 7.8 h each;
  - a dynamics night: `experiments/shared3_dynamics.json`;
  - a spare night.
- **Code constants** in `fjord/uplink_criteria.py`:
  - TOLERANCE_PP 0.50, RATIO 1.25;
  - FLOOR_PP −1.0, CONTROLLER_PP 1.0;
  - CLEAR_SHARE 0.975, FLOOR_LO_Q 2.5, CONTROLLER_LO_Q 1.0;
  - N_BOOT 10,000; FIDELITY_PP 0.5.

## Prediction recorded before the first night

From the simulator with dev tables ([`reports/shared3-prediction.md`](reports/shared3-prediction.md)).

| | C(int4) | C(pull-load) | C(adaptive) | H2c gap at 32 | pull-load vs best fixed at 32 |
|---|---|---|---|---|---|
| FIFO | 9.0 | 25.0 | 15.0 | +26 pp | +0.61 pp |
| FAIR | 7.5 | 19.5 | 13.4 | +30 pp | −0.06 pp (a tie) |

- **Expected outcome:** FIFO is supported. FAIR is supported with about 84% probability, limited by H2a at a true tie at N = 32.
- **Fidelity:** equivalence may fail (rehearsal +0.60 pp, 90% CI [−0.11, +1.25]); then the real-only analysis is the one to read.
- **Calibration** ([`reports/shared3-calibration.md`](reports/shared3-calibration.md)): boundary type-I ≤ 2% for H2c at the 1st percentile, 0% for H2a, ≤ 2% for H2b. H1 is 3.5–4.0% ± 2.5, within Monte Carlo error; reported as a limitation.

## Hashes at the freeze (sha256, first 16 hex)

- Code fingerprint on the hub and all three Pis, as `fjord.experiment.code_fingerprint` computes it: **eb11a688f1caa189**
- `experiments/shared3.json`: f167761897928a66
- `experiments/shared3_dynamics.json`: 6211f5bb11e58828
- `shared3-prediction.json`: f244150528a12579
- `shared3-prediction.md`: 23fc8e96234a84bc
- `shared3-theta.json`: ec7d95a15d7241b6
- `shared3-calibration.md`: 8ebf9bd152b22a09
- `fjord/uplink_criteria.py`: a36efce0b39c3547
- `fjord/uplink_check.py`: 79b4c2cdeb56e8d1
- `fjord/layout.py`: b9487c40ca6b40db
- `fjord/uplink.py`: 4daf8a617f2513cb
- `fjord/replay.py`: a2c6c1fb30653782
- `fjord/uplink_run.py`: 024d64e2097f322f

## Checking the hashes against this repository

- Every per-file hash above still matches the file in this repository, except `fjord/uplink_criteria.py`. That file holds the corrected scoring (now 43094cbb42677852); the correction is described in the deviations report.
- The run manifests in the log archive (`results/runs/shared3/manifest-r*.jsonl`) record the hash of every file the fingerprint covers, as it ran. Against that table, the only files in this repository that differ are `fjord/uplink_criteria.py` and `fjord/dynamics.py`.
- The code fingerprint of this repository is not `eb11a688f1caa189`, for three reasons: the corrected `fjord/uplink_criteria.py` and `fjord/dynamics.py`; `fjord/secondary.py`, written after the nights; and the `traces/real_*` and `traces/heldout_real_*` files, which were part of the fingerprint but are not redistributed (`scripts/fetch_traces.sh` regenerates them).
- The reports in `reports/` name files by their path relative to the repository root. The sha256 values that the deviations report gives for the two criteria reports are of the copies in `reports/`.
