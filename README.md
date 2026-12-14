```
                              /\        __ _               _       /\
                             /  \      / _(_) ___  _ __ __| |     /  \
                            /    \    | |_| |/ _ \| '__/ _` |    /    \
                           /      \   |  _| | (_) | | | (_| |   /      \
                          /        \  |_|_/ |\___/|_|  \__,_|  /        \
                          ~~~~~~~~~~~~~~|__/~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
```

Experimental framework for running distributed neural network inference on resource-constrained edge devices. A sensor executes ResNet-18 up to `layer2` and transmits a compact 2-bit activation to an inference hub. When prediction confidence is low, the hub requests two additional bits per activation value, subject to hub load.

<p align="center">
  <img src="docs/ontime-accuracy.png" width="720" alt="On-time accuracy against the number of sensors, under FIFO and SFQ">
  <br>
  <em>On-time accuracy across sensor counts on a shared 5 Mbit/s uplink with a 500 ms deadline.</em>
</p>

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
make setup
make test
```

## More

- [Evaluation rules](docs/frozen-rules.md), fixed before experiments
- [Raw logs](https://github.com/qiz-li/fjord/releases/tag/v1.0), attached to the v1.0 release
- [Reports](docs/reports)
