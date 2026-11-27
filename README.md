# spt-diffusion-classifier

Per-frame diffusion-state classification of single-particle tracks with a 1D-CNN and BiGRU, trained entirely on physics simulations and benchmarked against DeepSPT and ExaTrack.

![python](https://img.shields.io/badge/python-3.10-blue) ![pytorch](https://img.shields.io/badge/PyTorch-1.13-ee4c2c) ![license](https://img.shields.io/badge/license-MIT-green)

Membrane receptors such as GPCRs do not diffuse in one way. A single molecule can move freely, get trapped in a nanodomain, or show anomalous sub-diffusion, and it can switch between these within one trajectory. Single-particle tracking (SPT) in live cells records those trajectories, and reading the states out of short, noisy tracks is the hard part.

The repository has five parts.

- A simulator of 2D tracks with known per-frame ground truth. It covers Brownian motion, fractional Brownian motion (anomalous) and Brownian motion inside a reflecting corral (confined), with state switches inside a track. It is calibrated to a TIRF microscope with 30 ms frames and 15 to 45 nm localisation error.
- A sequence model (dilated temporal CNN and bidirectional GRU in PyTorch) that labels every frame of a track, so it detects transitions as well as states.
- A feature-based baseline, which is XGBoost on multi-scale MSD, gyration and step-correlation features with sticky-HMM smoothing.
- A benchmark that runs all methods, including the published DeepSPT U-Net ensemble and the ExaTrack HMM, on the same held-out simulations.
- Diagnostics that show where classification fails, broken down by track length, localisation error, diffusion coefficient, corral size and α.

![simulated tracks](figures/simulated_tracks.png)

## Results

Per-frame scores on 3000 held-out simulated tracks.

| Method | Mapped macro-F1 | Notes |
|---|---:|---|
| This model (1D-CNN and BiGRU) | 0.89 | recall is 0.92 Brownian, 0.87 anomalous, 0.89 confined |
| XGBoost and HMM (feature baseline) | 0.69 to 0.71 | earlier simulator version |
| DeepSPT, pretrained 2D ensemble | 0.68 | calls 52% of confined frames "subdiffusive" |
| ExaTrack (HMM) | 0.35 | has no anomalous state, finds 96% of confined frames |

The sequence model detects 69 to 70% of true state switches within ±3 frames, with 0.02 false switches per 100 frames on single-state tracks. Each method keeps its own state labels in the confusion matrices below. The mapping used for the F1 column is documented in [`benchmark/confusion_all_methods.py`](benchmark/confusion_all_methods.py).

![benchmark](figures/benchmark_confusion.png)

### What limits accuracy

[`scripts/acquisition_breakdown.py`](scripts/acquisition_breakdown.py) splits the errors by acquisition condition.

- Observation time matters much more than precision. Per-frame accuracy rises from 0.74 at 20 to 30 frames to 0.93 at 120 frames or more. Across 15 to 45 nm localisation error, F1 changes by only a few points.
- Confinement is detectable only when the wall is felt. Confined recall is 0.97 when the corral radius is small relative to the free-diffusion reach √(4D·n·Δt), and it collapses when the corral is larger than that.
- For experiments, this means trading localisation precision for longer tracks, through lower laser power, more photostable dyes or sparser labelling.

![training](figures/training_curve.png)

## Quickstart

```bash
pip install -r requirements.txt
python examples/quickstart.py        # simulate, classify with the pretrained model, score
```

```
300 simulated tracks, 22976 frames
per-frame macro-F1 0.930, accuracy 0.931
recall: Brownian 0.96, Anomalous 0.92, Confined 0.91
transitions found within +-3 frames: 0.80
```

![quickstart](figures/quickstart_example.png)

To use it on your own tracks, give positions in micrometres.

```python
from sptclass import classify, load
net = load()                                   # models/seq_v3.pt
results = classify(net, tracks, smooth=True)   # tracks is a list of (n_frames, 2) arrays
results[0]["states"]                           # per-frame state index, -1 if the track is under 20 frames
```

The model assumes Δt = 30 ms and 15 to 45 nm localisation error. For other acquisition settings, change the constants in `sptclass/simulate.py` and retrain.

## Repository layout

```
sptclass/
  simulate.py      multi-state track simulator (Brownian, fBm, corral) with per-frame ground truth
  model.py         1D-CNN and BiGRU, input encoding, sticky-HMM Viterbi, metrics, classify()
  features.py      multi-scale window features for the XGBoost baseline
scripts/
  train_seq.py     train the sequence model (--fresh draws new simulations every epoch)
  train_xgb.py     train the XGBoost and HMM baseline
  classify_tracks.py   classify real tracks and compare datasets with bootstrap CIs
  acquisition_breakdown.py   accuracy against sigma, length, D, corral size and alpha
benchmark/         shared test sims, DeepSPT runner, cross-method confusion matrices
models/seq_v3.pt   released weights and test metrics
```

## How the model works

Each track is encoded per frame as six channels. Five are scale-free. These are the step vector and step length normalised by the track's RMS step, and the position relative to the centroid normalised by the radius of gyration. The sixth is the log mean squared step, an absolute quantity that lets the network use the localisation-noise floor. Because the other channels are scale-free, the network cannot cheat on diffusion speed. In the simulator, fBm is scaled to have the same one-step mobility as Brownian motion, so only the shape of the motion separates the states.

The encoder is a 1×1 convolution followed by 12 residual blocks of dilated convolutions, with dilations from 1 to 32 repeated twice. Its receptive field is about 250 frames, longer than any training track. Its output feeds a 2-layer bidirectional GRU and a linear head over states. Training uses masked cross-entropy, AdamW with a one-cycle schedule and gradient clipping. Every epoch draws 100 000 freshly simulated tracks, so the network never sees the same trajectory twice. The best epoch is chosen on a separate validation seed, and the test seed is used once. A sticky-HMM Viterbi pass can optionally smooth the per-frame probabilities.

## Reproducing

```bash
SPT_SIM_VERSION=3 python scripts/train_seq.py 100000 3000 20 results/seq_v3 --fresh   # about 1.3 h on an RTX 4050
python scripts/train_xgb.py 25000 3000 results/xgb
python scripts/acquisition_breakdown.py
```

The DeepSPT and ExaTrack columns of the benchmark need those packages and their weights, which are not redistributed here. DeepSPT is described in Kæstel-Hansen et al., Nature Methods, and ExaTrack is available from its own repository.

## Context

This work is part of my research in the Gradinaru Lab (University of Toronto) on M1 muscarinic and A2A adenosine receptor dynamics in live-cell TIRF. A manuscript is in preparation. Experimental data are not included in this repository.

## License

MIT
