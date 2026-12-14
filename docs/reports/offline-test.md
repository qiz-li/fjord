# Offline test of the frozen refinement setting

35712 ImageNet validation test images, scored once. Threshold 0.63 on the first stage's confidence; bytes at zlib level 1. Rivals tuned on these images at refinement's bytes.

## Tables

- `accuracy-imagenet-test.npz` sha256 `c90fbb4dc25c1d57ee2d7c66702d0945ed3301da7ed32153fa181e77df264a06`
- `refine-imagenet-test.npz` sha256 `1ad153110fb44c27c7b2ec212dff5c1b8b14afea250308affa71d628d327ccd3`
- `refine-sweep-test.npz` sha256 `7d9353d687a9a4fd2271042d224d8b931e907b008635ea41e1926738c273d94d`

## Cross-checks

- layer2/fp32/- vs hit_fp32: 100.00% of images agree
- layer2/int2/p99.9 vs hit_first: 100.00% of images agree
- layer2/int2/mse vs hit_int2_mse: 100.00% of images agree
- layer2/int4/mse vs hit_int4_mse: 100.00% of images agree
- hit_first vs hit_first: 100.00% of images agree
- hit_second vs hit_refined: 100.00% of images agree

## zlib level 1

- Refinement: 69.20% at 18.8 KiB, 38.2% refined.
- Fixed INT4 (MSE clip): 69.33% at 29.1 KiB.
- Refinement minus INT4: -0.13 pp [-0.24, -0.00]; bytes 0.646 of INT4.

| Rival | Top-1 | KiB | Gate | Refinement above it, pp | 95% CI | Clearly above? |
|---|---:|---:|---|---:|---|---|
| resend-mse | 68.80 | 18.7 | margin | +0.40 | [+0.22, +0.59] | yes |
| resend-p99.9 | 69.03 | 18.6 | margin | +0.17 | [+0.04, +0.30] | yes |
| jpeg-gated | 68.66 | 18.3 | margin | +0.55 | [+0.30, +0.79] | yes |
| subset-fisher25 | 38.03 | 18.8 | conf | +31.17 | [+30.67, +31.67] | yes |
| subset-fisher50 | 46.79 | 18.8 | conf | +22.42 | [+21.95, +22.92] | yes |
| subset-fisher75 | 59.60 | 21.5 | conf | +9.61 | [+9.22, +10.01] | yes |
| subset-energy25 | 38.02 | 18.8 | margin | +31.18 | [+30.70, +31.69] | yes |
| subset-energy50 | 47.14 | 18.8 | margin | +22.06 | [+21.61, +22.55] | yes |
| subset-energy75 | 60.23 | 22.6 | conf | +8.97 | [+8.59, +9.38] | yes |
| fixed-mix | 68.42 | 18.8 | - | +0.79 | [+0.61, +0.98] | yes |

## zlib level 6 (reported only)

- Refinement: 69.20% at 17.8 KiB, 38.2% refined.
- Fixed INT4 (MSE clip): 69.33% at 27.8 KiB.
- Refinement minus INT4: -0.13 pp [-0.24, -0.00]; bytes 0.639 of INT4.

| Rival | Top-1 | KiB | Gate | Refinement above it, pp | 95% CI | Clearly above? |
|---|---:|---:|---|---:|---|---|
| resend-mse | 68.73 | 17.8 | margin | +0.47 | [+0.28, +0.67] | yes |
| resend-p99.9 | 69.03 | 17.4 | margin | +0.17 | [+0.04, +0.30] | yes |
| jpeg-gated | 68.64 | 17.7 | margin | +0.56 | [+0.32, +0.81] | yes |
| subset-fisher25 | 37.31 | 17.8 | conf | +31.89 | [+31.38, +32.39] | yes |
| subset-fisher50 | 45.95 | 17.8 | conf | +23.25 | [+22.80, +23.75] | yes |
| subset-fisher75 | 59.60 | 20.5 | conf | +9.61 | [+9.22, +10.01] | yes |
| subset-energy25 | 36.94 | 17.8 | conf | +32.26 | [+31.78, +32.75] | yes |
| subset-energy50 | 45.79 | 17.8 | margin | +23.42 | [+22.96, +23.92] | yes |
| subset-energy75 | 60.23 | 21.8 | conf | +8.97 | [+8.59, +9.38] | yes |
| fixed-mix | 68.38 | 17.8 | - | +0.82 | [+0.64, +1.02] | yes |

## Plain formats

| Format | Top-1 | Mean KiB (level 1) | Mean KiB (level 6) |
|---|---:|---:|---:|
| INT2 p99.9 (first stage) | 67.99 | 11.9 | 10.9 |
| INT2 MSE | 68.18 | 16.1 | 15.6 |
| INT4 MSE | 69.33 | 29.1 | 27.8 |
| INT4 p99.9 | 69.17 | 29.4 | 28.1 |
| JPEG Q75 | 66.85 | 9.9 | 9.9 |
| JPEG Q90 | 68.65 | 16.3 | 16.3 |
| FP32 | 69.44 | - | - |

## Rule

- Lower 95% bound vs INT4: -0.24 pp (needs at least -0.30): pass.
- Bytes vs INT4 at level 1: 0.646 (needs at most 0.65): pass.
- Clearly above re-send and every feature subset at equal bytes: pass. Not cleared: none.

**Verdict: PASS**
