<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

3D ionospheric tomography from a single epoch of GNSS observations

**English** · [简体中文](README_ZH.md)

<a href="https://li-shutong.github.io/IONIC/?v=3"><img src="assets/readme/project.svg" height="34" alt="Project page"></a> <a href="https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes"><img src="assets/readme/code.svg" height="34" alt="Code"></a> <a href="https://li-shutong.github.io/IONIC/?v=3#video"><img src="assets/readme/video.svg" height="34" alt="Video (1:33)"></a> <a href="docs/reproduction.md"><img src="assets/readme/protocol.svg" height="34" alt="Reproduction guide"></a>

<a href="https://li-shutong.github.io/IONIC/?v=3#video"><img src="assets/preview.webp" width="720" alt="IONIC research video preview. Open the player for the full-resolution MP4."></a>

</div>

## Overview

A GNSS ray measures the integral of electron density along its path. Many vertical profiles can give the same integral. **IONIC learns a spatial prior** from six years of NeQuick simulations and observations collected throughout 2025, including 593.5 million screened GNSS measurements.

Given a single epoch of observations, IONIC reconstructs the 3D electron density field over China and neighboring regions from 90 to 1,000 km. A forward pass took about **6.8 ms on a CPU**, with no explicit background field or iterative optimization at inference.

## Method

[![GNSS rays, five parameter maps and a reconstructed 3D electron density field](assets/readme/method.png)](assets/readme/method.png)

*Inference schematic. Time and space weather inputs are omitted for clarity.*

1. **Estimate parameter maps.** Iono-Trans uses multihead attention to combine ray geometry and slant total electron content (STEC) with time and 11 space weather variables.
2. **Reconstruct vertical profiles.** Iono-Dec converts the five parameters at each grid point into an electron density profile. They describe the F2 critical frequency (foF2), peak height (hmF2), bottomside thickness (B₀), topside scale height (H₀) and E layer critical frequency (foE).

During fine-tuning, two sparse observation types constrain the same maps. Ionosondes provide four parameters directly, excluding H₀. COSMIC-2 radio occultation (RO) profiles constrain the decoded density at each tangent point. Both losses update Iono-Trans while Iono-Dec remains frozen.

## Results

Electron density RMSE is in **10¹¹ electrons m⁻³**. Reductions are relative to NeQuick.

| Observations | NeQuick | IONIC | Reduction |
| :--- | ---: | ---: | ---: |
| Ionosonde · below the F2 peak | 3.988 | **1.699** | 57.4% |
| COSMIC-2 RO · above the F2 peak | 7.207 | **2.622** | 63.6% |
| Swarm · in situ | 5.061 | **2.142** | 57.7% |
| COSMIC-2 IVM · in situ | 6.550 | **2.555** | 61.0% |

The first two rows use profiles from days held out from training. Swarm and the COSMIC-2 Ion Velocity Meter (IVM) provide independent measurements along satellite orbits. Run <code>python3 tools/rmse.py</code> from the project root to verify the reductions.

<details>
<summary>Electron density at 300 km over one day</summary>

![Twelve reconstructions of electron density at 300 km](assets/readme/day.png)

*Reconstructions at two-hour intervals in universal time. The band of enhanced density shifts westward and weakens later in the day.*

</details>

## Reproduction

### CPU forward test

The [model code](https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes) lives in a separate repository. Run these commands in an empty directory with Bash and Python 3.12 to fetch the tested revision. The test uses 32 synthetic rays and random weights to check tensor shapes and finite values.

```bash
git clone https://github.com/li-shutong/IONIC.git
git clone --filter=blob:none --sparse https://github.com/li-shutong/LEI-Net.github.io.git ionic-source
git -C ionic-source sparse-checkout set Codes
git -C ionic-source checkout 20f3afacd19dfbef469fdddc25bf393899fe4725
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ionic-source/Codes/requirements.txt
python IONIC/tools/check_forward.py ionic-source/Codes
```

```text
maps: (1, 5, 100, 100)
density: (1, 100, 100, 100)
```

### Training and evaluation

Follow the [reproduction guide](docs/reproduction.md) for data sources, directory layout and [differences between the released defaults and the study settings](docs/reproduction.md#release-defaults-and-study-settings). The code release excludes observations and trained weights. Request checkpoints from [shuchangzhang@whu.edu.cn](mailto:shuchangzhang@whu.edu.cn).

<details>
<summary>Training and evaluation commands</summary>

After setting <code>IONIC_DATA</code> and preparing the input files, run the following from the directory used for the CPU test. With both trained checkpoints installed, skip the three training commands.

```bash
cd ionic-source/Codes
python prepare_tec.py
python split.py --seed 42

python train_decoder.py --gpu-ids 0,1
python pretrain.py --gpu-ids 0,1
python finetune.py --gpu-ids 0,1

python test.py --gpu-ids 0
```

The evaluation writes parameter metrics to <code>adap/result.txt</code> and profile metrics to <code>adap/edp.txt</code>. Swarm and IVM evaluation requires separate matching along the satellite tracks.

</details>

[Project page](https://li-shutong.github.io/IONIC/?v=3) · [Code](https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes) · [Data and instructions](docs/reproduction.md) · [Credits](docs/site.md)
