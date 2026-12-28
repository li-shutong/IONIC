<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

**3D ionospheric tomography from a single epoch of GNSS observations**

**English** · [简体中文](README_ZH.md)

<a href="https://li-shutong.github.io/IONIC/"><img src="assets/readme/project.svg" height="36" alt="Project page"></a> <a href="https://li-shutong.github.io/IONIC/#video"><img src="assets/readme/video.svg" height="36" alt="Video · 1:33"></a> <a href="docs/reproduction.md"><img src="assets/readme/protocol.svg" height="36" alt="Reproduction"></a>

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

### Quick start · Check the reported improvements

With Git and Python 3.8 or later, run the following commands. The check uses only the Python standard library.

```bash
git clone https://github.com/li-shutong/IONIC.git
cd IONIC
python3 tools/rmse.py
```

This recalculates the percentage reductions from the reported RMSE values. To compute RMSE from your own matched prediction and observation pairs, use the [CSV example](docs/reproduction.md#evaluate-matched-observations).

### Training and inference

The [experimental protocol](docs/reproduction.md) covers data sources, screening, the day-level split, synthetic pretraining, fine-tuning and evaluation. This checkout includes the evaluation helper, figures and project website. End-to-end replication also requires the model implementation, prepared observations, original split and trained weights or retraining.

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
