<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

**3D ionospheric tomography from a single epoch of GNSS observations**

**English** · [简体中文](README_ZH.md)

<a href="https://li-shutong.github.io/IONIC/"><img src="assets/readme/project.svg" height="36" alt="Project page"></a> <a href="https://li-shutong.github.io/IONIC/#video"><img src="assets/readme/video.svg" height="36" alt="Video · 1:33"></a> <a href="https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes"><img src="assets/readme/code.svg" height="36" alt="Code"></a> <a href="docs/reproduction.md"><img src="assets/readme/protocol.svg" height="36" alt="Reproduction"></a>

<a href="https://li-shutong.github.io/IONIC/#video"><img src="assets/preview.webp" width="100%" alt="IONIC research film · select for full-resolution playback"></a>

</div>

## Overview

**Can observations collected over many days reveal the vertical structure missing from a single snapshot?** Each GNSS ray measures an integral of electron density. Different vertical profiles can produce the same integral, especially where few rays cross.

IONIC learns a prior on profile shapes from six years of simulations, then adapts the mapping from rays to ionospheric structure using observations collected throughout 2025. At inference, it reconstructs the electron density field over China and neighboring regions from **90 to 1,000 km** in one forward pass. It needs no explicit background field or iterative solver at each epoch.

| Screened GNSS measurements | CPU time per reconstruction | Swarm RMSE reduction | COSMIC-2 IVM RMSE reduction |
| :---: | :---: | :---: | :---: |
| **593.5 million** | **6.8 ms** | **57.7%** | **61.0%** |

Both reductions compare IONIC with NeQuick on independent satellite measurements.

## Method

[![GNSS inputs, joint supervision and the five parameters of an electron density profile](assets/readme/architecture.png)](https://li-shutong.github.io/IONIC/#method)

1. **Estimate five parameter maps.** Iono-Trans uses multihead attention to combine GNSS ray geometry and slant total electron content (STEC) with time and 11 space weather variables.
2. **Reconstruct vertical profiles.** At each grid point, Iono-Dec maps the F2 critical frequency and peak height (foF2, hmF2), bottomside thickness (B₀), E critical frequency (foE) and topside scale height (H₀) to electron density as a function of altitude.
3. **Learn from sparse observations.** Ionosondes directly constrain four parameters at fixed stations. COSMIC-2 radio occultation (RO) profiles constrain the decoded density at moving tangent points. Both losses update Iono-Trans through the same parameter maps while the pretrained decoder stays frozen.

## Reproduction

### 1. Install and run a forward pass

The [model implementation](https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes) lives in a separate repository. These commands fetch the tested revision and run both modules on CPU using Python 3.12 and Bash. No observations or weights are required.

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

The check passes 32 synthetic rays through randomly initialized modules and verifies the shapes and finite values. It does not test accuracy.

### 2. Prepare data, train and evaluate

Follow the [data layout and training guide](docs/reproduction.md) to set `IONIC_DATA`. Data and weights are distributed separately. Request checkpoints from [shuchangzhang@whu.edu.cn](mailto:shuchangzhang@whu.edu.cn). With both trained checkpoints in place, run the preparation steps and skip directly to the test command.

```bash
cd ionic-source/Codes
python prepare_tec.py
python split.py --seed 42

python train_decoder.py --gpu-ids 0,1
python pretrain.py --gpu-ids 0,1
python finetune.py --gpu-ids 0,1

python test.py --gpu-ids 0
```

The test writes parameter metrics to `adap/result.txt` and profile metrics to `adap/edp.txt`. Check the [release defaults against the study settings](docs/reproduction.md#release-defaults-and-study-settings) before comparing results. To verify the reductions below, run `python3 tools/rmse.py` from the IONIC project root.

## Results

![Twelve reconstructions of electron density at 300 km](assets/readme/day.png)

*Electron density at 300 km, sampled every two hours in UT. The enhanced band in the south shifts westward and weakens later in the day.*

### Electron density RMSE

Values are in **10¹¹ electrons m⁻³**. Lower is better. Reductions are relative to NeQuick.

| Evaluation | Observation | NeQuick | IONIC | Reduction |
| --- | --- | ---: | ---: | ---: |
| Held-out profiles | Ionosonde · below F2 peak | 3.988 | **1.699** | 57.4% |
| Held-out profiles | COSMIC-2 RO · above F2 peak | 7.207 | **2.622** | 63.6% |
| Independent instruments | Swarm | 5.061 | **2.142** | 57.7% |
| Independent instruments | COSMIC-2 IVM | 6.550 | **2.555** | 61.0% |

The first two tests use new days from observation types used for training. Swarm and the COSMIC-2 Ion Velocity Meter (IVM) test the reconstructed field along independent satellite tracks. [Explore the comparisons](https://li-shutong.github.io/IONIC/#results).

## Resources

[Data sources and experimental settings](docs/reproduction.md) · [Website and asset credits](docs/site.md)
