# Neural vs Classical Receiver: An Honest 6G OFDM Benchmark

A small, reproducible experiment: can a lightweight 2D-ResNet neural receiver replace the classical **LS + LMMSE** receiver on an OFDM link with a 3GPP fading channel, and what happens when conditions change at test time?
Built with **NVIDIA Sionna 2.2.1** (link-level simulation) and **PyTorch**, trained on a free Colab T4. This is a simulation + benchmarking pipeline, not a product.

![pipeline](results/architecture.png)

## Setup
| | |
|---|---|
| Grid | 14 OFDM symbols x 64 subcarriers, 30 kHz spacing, 16-QAM, single antenna |
| Channel | 3GPP TR 38.901 CDL-A, 3.5 GHz, **training: 10 m/s (about 117 Hz Doppler), 100 ns delay spread** |
| Pilots | fixed QPSK pilot sequence, OFDM symbols 2 and 11 |
| Metric | uncoded BER vs **Eb/N0** (pilot overhead included), 20 x 64 = 1280 slots per point |
| Training | 12,000 steps, batch 64, Eb/N0 uniform in 0-20 dB, BCE on bit LLRs of data resource elements, AdamW + cosine LR |
| Unseen stress tests | 30 m/s (350 Hz) / 1 pilot symbol (index 6) / 250 ns delay spread / all three combined |

## Receivers
- **LS+LMMSE**: LS channel estimate (linear interpolation) -> LMMSE equaliser -> APP demapper (Sionna blocks).
- **Perfect-CSI LMMSE**: same chain with the true channel, a reference for what better channel knowledge could give.
- **NN-raw** (224,644 params): input = received grid, pilot mask, noise level. No channel estimate.
- **NN-cond** (226,948 params): NN-raw inputs + LS channel estimate + 1-tap equalised grid.

All receivers are evaluated on exactly the same bits, channel realisations and noise (paired comparison).

## Results
![BER vs Eb/N0](results/ber_vs_ebno.png)
![Stress tests](results/stress_tests.png)

BER (lower is better):

| Scenario | Eb/N0 | LS+LMMSE | Perfect-CSI LMMSE | NN-raw | NN-cond |
|---|---|---|---|---|---|
| Training condition (10 m/s, pilots 2 & 11, 100 ns) | 10 dB | 3.32e-02 | 1.45e-02 | 2.00e-02 | 1.66e-02 |
| Training condition (10 m/s, pilots 2 & 11, 100 ns) | 20 dB | 1.47e-03 | 7.75e-04 | 2.61e-03 | 1.08e-03 |
| Unseen: 30 m/s | 10 dB | 3.62e-02 | 1.67e-02 | 2.65e-02 | 1.94e-02 |
| Unseen: 30 m/s | 20 dB | 2.23e-03 | 1.09e-03 | 7.67e-03 | 1.77e-03 |
| Unseen: 1 pilot symbol (index 6) | 10 dB | 3.88e-02 | 1.40e-02 | 6.98e-02 | 2.09e-02 |
| Unseen: 1 pilot symbol (index 6) | 20 dB | 6.64e-03 | 9.47e-04 | 7.02e-02 | 5.29e-03 |
| Unseen: 250 ns delay spread | 10 dB | 4.47e-02 | 2.38e-02 | 3.74e-02 | 2.75e-02 |
| Unseen: 250 ns delay spread | 20 dB | 3.47e-03 | 1.93e-03 | 1.10e-02 | 3.18e-03 |
| Unseen: all three combined | 10 dB | 7.32e-02 | 2.24e-02 | 9.93e-02 | 5.21e-02 |
| Unseen: all three combined | 20 dB | 3.63e-02 | 1.88e-03 | 9.35e-02 | 3.07e-02 |

Full curves: `results/results.json`, summary table: `results/summary.md`.

**What the data shows**
- **NN-cond has a lower BER than LS+LMMSE at all 9 Eb/N0 points in all 5 scenarios.** In the training condition it removes about 50% of the bit errors at 10 dB and 27% at 20 dB. At 20 dB the gain over the five scenarios is 8-27%; the smallest one (250 ns delay spread) is within noise.
- The gain is limited by the LS estimate it is conditioned on: NN-cond closes 89% of the LS -> perfect-CSI gap at 10 dB in the training condition, but only 24% (1 pilot symbol) and 16% (all three combined) at 20 dB.
- **NN-raw** learns a working receiver from scratch: it beats LS+LMMSE up to about 15 dB in the training condition (-40% BER at 10 dB), but is worse at 17.5-20 dB (+78% at 20 dB) and is **brittle on unseen conditions**: with one pilot symbol its BER at 20 dB is 7.0e-02 vs 6.6e-03 for LS+LMMSE.

## Complexity (Tesla T4)
| Receiver | Trainable params | Conv GFLOPs / slot | Latency, batch 1 (ms) | Latency, batch 16 (ms) |
|---|---|---|---|---|
| LS + LMMSE + demapper (Sionna) | 0 | not counted | 4.08 | 4.34 |
| NN-raw | 224,644 | 0.40 | 1.26 | 2.41 |
| NN-cond (network only) | 226,948 | 0.41 | 1.45 | 2.52 |
| NN-cond (LS + network) | 226,948 | 0.41 | 3.31 | 4.21 |

Latency is wall-clock median with `cuda.synchronize()`. It compares Sionna reference code with a PyTorch network (small batches are kernel-launch bound), so it is indicative, not a hardware-optimised comparison. FLOPs count convolutions only.

![complexity](results/complexity_latency.png)
![training loss](results/training_loss.png)

## Limitations
- Single-antenna, uncoded BER, one fixed 14 x 64 grid; not a full 5G/6G link.
- One training run per network (one seed, no error bars). With 1280 slots per point, differences below roughly 10% should be treated as ties.
- The neural receivers were trained only on the training condition; stress tests are unseen conditions, not retrained ones.
- NN-cond uses the same LS estimate as the classical receiver, so it is a learned refinement of the classical pipeline, not a fully end-to-end receiver.

## Bugs found along the way (and why there is a consistency check)
The first versions of this experiment gave wrong conclusions, which is why the notebook now contains sanity checks:
1. **Random pilots.** Sionna's built-in Kronecker pilot pattern draws *new random QPSK pilots for every resource grid*. A network trained on one grid had never seen the pilots of any other grid, so NN-raw reached a good training loss but ~random BER on every test grid. Fix: a fixed pilot sequence (`make_pilot_pattern`) and a consistency check on a *fresh* link.
2. **BatchNorm.** Every training batch used a single Eb/N0, so BatchNorm statistics did not match test-time statistics and hurt accuracy at high SNR. Fix: GroupNorm.
3. A static channel (speed never applied) and a wrong data mask in an early draft; both are now asserted in the notebook.

## Reproduce
1. Open `experiment.ipynb` in Google Colab, Runtime -> **T4 GPU**.
2. Run once with `QUICK_TEST = True` (a few minutes, separate output folder), then set it to `False` and *Run all* (about 25-30 min). Checkpoints go to Google Drive and training resumes automatically after a session reset.
3. Outputs: `results/` (PNG plots, `results.json`, `summary.md`) and `model.py`.

Tested with Sionna 2.2.1, torch 2.14.1+cu130, Tesla T4 (see `requirements.txt`).

## Repository
```
experiment.ipynb   full pipeline (simulation, baselines, training, evaluation, plots)
model.py           NeuralReceiver2D (PyTorch)
requirements.txt
results/           plots, results.json, summary.md, architecture.png
```

## Notes
Parts of the code were written with AI assistants; every number in this README comes from `results/results.json`, produced by running the notebook. Link-level simulation uses [NVIDIA Sionna](https://github.com/NVlabs/sionna).
