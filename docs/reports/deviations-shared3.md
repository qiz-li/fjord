# Deviations from the frozen analysis: shared3 (dated 2026-12-11)

The rules, configurations, runtime code (fingerprint `eb11a688f1caa189`) and collected data are unchanged. Two analysis-side issues were found after all nights were complete. One was a defect in the frozen scoring code, found after the confirmatory test-set result was seen. Both are reported here with the as-frozen output.

## 1. Confidence groups of pull frames indexed the wrong images on test tables

**What the rule says.** Accuracy comes from per-image offline tables. For pull policies it is a plug-in estimate within three confidence groups of the first stage (≥ 0.63, 0.39–0.63, < 0.39): per group, the share of frames answered by the deadline and refined by the deadline, measured in the runs, times that group's first-stage and refined accuracy from the tables.

**The defect.** `uplink_criteria.counts()` took a pull frame's group as `t.group[f["image"]]`. `f["image"]` is the index of the image the sensor sent, from the dev store. On dev tables that index is the same image, so the lookup is correct. On test tables, row `i` is a different image, so the lookup put each frame in the confidence group of an unrelated test image. The hub pulls exactly the low-confidence frames, so pulled frames were scattered across the groups at random. `dynamics.Accuracy.estimate()` had the same lookup.

**How it was found.** On test, pull and pull-load at N = 1 scored 68.49%, against 69.20% for the same frozen refinement rule in the offline test on the same 35,712 test images. With no load, the two should agree. With the pulled share spread uniformly across groups (36.2%), the formula gives 68.46%, which reproduces the defect. With pulls in the right groups, it gives 69.20%, which reproduces the offline test.

**The fix.** `Tables` gains `sent_conf`: the first-stage confidence of the images the sensors send, indexed by a frame's `image`. For dev tables it equals the table's own confidence, so behaviour is unchanged. For test tables it is the dev refinement table's `conf_first`. `counts()` and `dynamics.Accuracy` take a frame's group from `sent_conf`. Per-group accuracies still come from the test images. Check: the live first-stage confidence logged by the sensors matches the dev table's `conf_first` for the same index (maximum difference 0.003; 912 of 912 frames checked fall in the same group). Three regression tests fail under the old lookup and pass under the fix. Fixed policies, JPEG and the adaptive baseline (grouped by the format it sent) are unaffected. So are every dev-table result: the rehearsal, the prediction, the calibration and the dev-scoring sensitivity.

**Effect.**

| | As frozen (defect) | Fixed |
|---|---|---|
| Headline | not supported under both bottlenecks | **supported under both bottlenecks** |
| FIFO: C(pull-load) vs C(int4) | 0.0 vs 9.3 | 25.0 vs 9.3 (clear in 100% of resamples) |
| FIFO: H2a worst lower bound / H2b / H2c | −1.00 pp / −0.09 pp / +28.8 pp | −0.25 pp / +0.55 pp [+0.35, +0.68] / +29.4 pp |
| FAIR: C(pull-load) vs C(int4) | 0.0 vs 7.1 | 19.0 vs 7.1 (clear in 100% of resamples) |
| FAIR: H2a worst lower bound / H2b / H2c | −1.00 pp / −0.08 pp / +33.9 pp | −0.31 pp / +0.47 pp [+0.32, +0.60] / +34.4 pp |

Every pre-registered sensitivity analysis (two-stage bootstrap, real-device frames only, correlated slowdowns dropped, dev scoring) is supported under the fix. Replay fidelity is demonstrated in both versions.

**Weight.** The fix restores the pre-registered definition; it does not choose among alternatives. But it was made after the test result was seen, so the confirmatory claim rests on a corrected analysis, not on the frozen code as run. Both outputs are kept:
- `criteria-shared3-test-asfrozen.md` (sha256 `52a2a58124801951dd399d6153523532605d3b0fda4cfb00698547c29719e346`);
- `criteria-shared3.md` (fixed; sha256 `3d6df1238d7bac2a5747af3243558ee10e2e5596c189bc30788c8ae3507584a8`).

The fixed result agrees with the prediction recorded before the first confirmatory night (C(pull-load) 25.0 FIFO, 19.5 FAIR) and with the offline frozen test, which passed on the same tables.

## 2. Validity verdict hashes do not commit to the data

`uplink_check` writes a verdict file holding only `{valid, invalid_runs, rep}`. Any all-valid night of the same repetition number therefore has the same hash. Night D's repetitions 0, 1 and 2 share hashes with C1, C2 and C3. The verdicts are correct, but their hashes do not identify which runs they cover. The frozen code was not changed. Instead, the frame data of each night was hashed after the night and before the test pass. Method: SHA-256 over the night's frame logs (the run files named `*__r<rep>*.jsonl`, not the manifest or hub-start files) in sorted file-name order, updating with each file name including its extension and then its bytes.

| Night | Runs | Frame data SHA-256 |
|---|---:|---|
| C1 (`shared3` r0) | 184 | `33befe611ad7a343b9f2656f98847633fb9db3e2caac36c4fafcffea9bb0f27b` |
| C2 (`shared3` r1) | 184 | `60bda592eb85a5c49d4c8745dd3b2c1481aa33364c914eafe1ae5b410a586229` |
| C3 (`shared3` r2) | 184 | `850313d366d465d9ea5acda841c59250c796248db4d67b404e7d6f243d409381` |
| D (`shared3_dynamics` r0) | 52 | `24115efcfddeff498d304181526e3c4e96fa6cec6208306606ab4a5234230478` |
| D (`shared3_dynamics` r1) | 52 | `fdb9eee9fcb6fd7b676cda46abe01fb3f71d02438539089114f25f484fc18736` |
| D (`shared3_dynamics` r2) | 52 | `4ec6f440d0d0e6e23ae2d3bc148328cd36615d019ec8c5b21d87e9c54e184f98` |

## Other departures from the schedule (not analysis changes)

- Night D ran three repetitions back to back, because the configuration has no per-group repetition limit. Each repetition also re-ran the 300-packet buffer and JPEG Q75 groups. As planned, only repetition 0 of those groups is used (`secondary-shared3_dynamics-test.md`). Repetitions 1 and 2 of them are unused extra data. All three dynamics repetitions are used, as designed. The spare night was not needed.
- JPEG Q75 ran at 12 N values (11 plus N = 1) per discipline, not the 11 in the schedule table.
- The buffer and JPEG Q75 report is produced by `fjord/secondary.py`, written after the nights. It uses the criteria's own estimate and bootstrap, and it is reported only.
