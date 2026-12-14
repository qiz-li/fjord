# fjord

An experimental framework for running distributed neural network inference on resource-constrained edge devices. A sensor executes ResNet-18 up to `layer2` and transmits a compact 2-bit activation to an inference hub. When prediction confidence is low, the hub requests two additional bits per activation value, subject to the current hub load.

## Results

<p align="center">
  <img src="docs/ontime-accuracy.png" width="720" alt="On-time accuracy against the number of sensors, under FIFO and SFQ">
  <br>
  <em>On-time accuracy across sensor counts on a shared 5 Mbit/s uplink with a 500 ms deadline,<br>pooled over three experimental nights.</em>
</p>

Estimated sensor capacity, the number of sensors supported within 0.5 pp of INT4's offline accuracy:

| Policy | FIFO | SFQ |
|---|---:|---:|
| Fixed INT4 | 9.3 | 7.1 |
| Predictive INT4/INT2 switching | 16.4 | 12.6 |
| Refinement | 23.9 | 20.2 |
| Refinement + load control | 25.0 | 19.0 |

Refinement reduces average payload by 35% while preserving near-INT4 accuracy, supporting approximately 2.7× as many sensors with load control. Under overload, load control maintains on-time accuracy near 68%, while plain refinement falls below 40%. The evaluation criteria were fixed before experimentation ([frozen rules](docs/frozen-rules.md)).

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Hardware experiments: three Raspberry Pi 3 B+ boards, an Ethernet switch and an inference hub. Tested on Raspberry Pi OS Lite (64-bit) and macOS.

## Setup

```bash
make setup
make test
```

Tests require neither hardware nor ImageNet.

## Data and reproducibility

- `scripts/fetch_imagenet.sh` downloads the validation shards and requires access to `ILSVRC/imagenet-1k` on Hugging Face.
- Extract the release artifact `fjord-shared3-logs.tar.zst` in the repository root to obtain `results/`.
- Reproducing the accuracy estimates requires generating the per-image accuracy tables from ImageNet.

## Repository structure

- `fjord/`: codec, sensor, hub, experiment runners, scoring and network simulator.
- `experiments/`: experiment configurations, including the final `shared3.json` and `shared3_dynamics.json`.
- `scripts/`: hardware setup, data preparation and offline evaluation.
- `docs/`: frozen evaluation rules, experimental results and analysis reports.
