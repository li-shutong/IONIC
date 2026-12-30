<div align="center">

<h1>IONIC: Ionospheric One-forward Network<br>with Interpretable Coupling</h1>

3D ionospheric tomography from a single epoch of GNSS observations

**English** · [简体中文](README_ZH.md)

<a href="https://li-shutong.github.io/IONIC/?v=3"><img src="assets/readme/project.svg" height="34" alt="Project page"></a> <a href="Codes"><img src="assets/readme/code.svg" height="34" alt="Code"></a> <a href="https://li-shutong.github.io/IONIC/?v=3#video"><img src="assets/readme/video.svg" height="34" alt="Video (1:33)"></a> <a href="#reproduction"><img src="assets/readme/protocol.svg" height="34" alt="Reproduction guide"></a>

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

### IONIC reproduces classic ionospheric phenomena

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/#northern-crest"><img src="assets/readme/northern-crest.webp" width="480" alt="Equatorial fountain effect and growth of the northern EIA crest, 00–10 UT"><br>Fountain effect</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/#westward-shift"><img src="assets/readme/westward-shift.webp" width="480" alt="Westward shift of the high-density region, 03–12 UT"><br>Westward shift</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://li-shutong.github.io/IONIC/#evening-descent"><img src="assets/readme/evening-descent.webp" width="480" alt="Post-sunset descent of the F-region peak, 08–17 UT"><br>Peak descent</a>
    </td>
  </tr>
</table>

### Reconstruction accuracy against observations

Electron density RMSE is in **10¹¹ electrons m⁻³**. Reductions are relative to NeQuick.

| Observations | NeQuick | IONIC | Reduction |
| :--- | ---: | ---: | ---: |
| Ionosonde · below the F2 peak | 3.988 | **1.699** | 57.4% |
| COSMIC-2 RO · above the F2 peak | 7.207 | **2.622** | 63.6% |
| Swarm · in situ | 5.061 | **2.142** | 57.7% |
| COSMIC-2 IVM · in situ | 6.550 | **2.555** | 61.0% |

The first two rows use profiles from days held out from training. Swarm and the COSMIC-2 Ion Velocity Meter (IVM) provide independent measurements along satellite orbits. Run <code>python3 Codes/tools/rmse.py</code> from the project root to verify the reductions.

<details>
<summary>Electron density at 300 km over one day</summary>

![Twelve reconstructions of electron density at 300 km](assets/readme/day.png)

*Reconstructions at two-hour intervals in universal time. The band of enhanced density shifts westward and weakens later in the day.*

</details>

## Reproduction

### CPU forward test

Run these commands in an empty directory with Bash and Python 3.12. The test uses 32 synthetic rays and random weights to check tensor shapes and finite values.

```bash
git clone --depth 1 https://github.com/li-shutong/IONIC.git
cd IONIC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Codes/requirements.txt
python Codes/tools/check_forward.py Codes
```

```text
maps: (1, 5, 100, 100)
density: (1, 100, 100, 100)
```

The CPU test was verified with Python 3.12 and PyTorch 2.8.0. It checks the forward pass only. For GPU training, install a [CUDA-compatible PyTorch build](https://pytorch.org/get-started/locally/) before installing the remaining dependencies.

<details>
<summary>Data preparation, training and evaluation</summary>

### Prepare observations and checkpoints

The code release excludes data and weights. Request weights from [shuchangzhang@whu.edu.cn](mailto:shuchangzhang@whu.edu.cn). Follow the [source directory layout](Codes/README.md) and set `IONIC_DATA` to the absolute path of your prepared data. Paths below assume a POSIX shell.

```bash
cd Codes
export IONIC_DATA=/absolute/path/to/your/data
python prepare_tec.py
python split.py --seed 42
```

| Relative to IONIC_DATA | Required content |
| --- | --- |
| `Adap/TEC/` | Daily STEC MAT or NetCDF files. Preprocessing writes daily NPZ files to `Adap/TEC/prepared/`. |
| `COSMIC2/Orin_Data/` and `ionosonde/<station>/` | Daily ionPrf observations and station SAO files. Set `IONIC_IONOSONDE` for an alternative station root. |
| `OMNI/data/omni_30min_json/` and `OMNI/data/omni_30min/` | Kp records and OMNI CSV files. |
| `Train/Split/`, `TEC/TEC/` and `NeQuick/Data/` | Simulation manifests, synthetic ray files, JSON/ne16 volumes and drivers.csv for training. |

The split script creates `adap/split/{train,val,test}.txt` inside Codes. Keep the exact manifests alongside checkpoints. A fixed seed alone cannot recover the same split if the input records differ.

### Evaluate trained weights

Place the fine-tuned transformer at `adap/checkpoints/best.pt` and the column decoder at `train/checkpoints/dec/column/best.pt`. Only load trusted checkpoints. Run from `Codes`.

```bash
python test.py --gpu-ids 0 --limit 2 --result adap/check_result.txt --edp-out adap/check_edp.txt
python test.py --gpu-ids 0
```

The full run writes five-parameter metrics to `adap/result.txt` and profile metrics to `adap/edp.txt`. It evaluates held-out profiles. Swarm and IVM require separate along-track matching.

### Train from scratch

With the simulated data and real observation splits prepared, run these commands in **a fresh checkout without checkpoints**. The example uses two visible GPUs.

```bash
python train_decoder.py --gpu-ids 0,1
python pretrain.py --gpu-ids 0,1
python finetune.py --gpu-ids 0,1
python test.py --gpu-ids 0
```

The three training stages write `train/checkpoints/dec/column/best.pt`, `train/checkpoints/link/best.pt` and `adap/checkpoints/best.pt`, respectively. Pretraining and fine-tuning accept `--resume-epoch N` after N completed epochs.

#### Release defaults and study settings

The commands above use the pinned implementation's defaults. Record overrides and split manifests when comparing runs.

| Setting | Released scripts | Study protocol |
| --- | --- | --- |
| Kp filter | Exclude Kp ≥ 5 when available | Exclude Kp > 6 |
| Decoder | 30 epochs, batch 4 | Up to 50 epochs, batch 8 |
| Transformer pretraining | Batch 8 × 4 accumulation steps | Effective batch 32 |
| Fine-tuning | Batch 8 × 10 accumulation steps, initial LR 1e−5 | Batch 32, initial LR 1e−4 |

The implementation uses a 100 × 100 × 100 output grid. The 200 × 200 × 1,000 grid described below refers to generation of synthetic fields. Review the settings before comparing numerical results. Changing the data cutoff changes which observations can enter the split.

### Evaluate matched observations

After returning to the IONIC project root (the directory containing Codes/), using Python 3.8 or later, check the percentage reductions from the four reported pairs of RMSE values.

```bash
python3 Codes/tools/rmse.py
```

For a calculation from scratch, prepare one CSV per test set. Each row must contain measurements and predictions at the **same time, location and altitude** in the same units. This example contains two synthetic points solely to test the calculation.

```bash
printf 'observed,nequick,ionic\n4,2,3\n6,8,7\n' > example.csv
python3 Codes/tools/rmse.py example.csv
```

Expected output

```text
2 points: NeQuick 2.000 | IONIC 1.000 | reduction 50.0%
```

For each model, the helper takes the square root of the mean of squared residuals, weighting every CSV row equally. It reports `100 × (1 − RMSE_IONIC / RMSE_NeQuick)`. Use densities in units of 10¹¹ electrons m⁻³ to match the displayed scale. If your data are in electrons m⁻³, divide each value by 10¹¹ first. Keep profile tests and satellite instruments separate. The helper assumes you have already performed matching, selection and quality control.

### Study protocol · Data sources

The study covers China and neighboring regions (3.55°–57.45° N, 83.12°–145.68° E) from 90 to 1,000 km. Observations span 2025.

| Data source | Role | Preparation |
| --- | --- | --- |
| National Earthquake Data Center, China · 251 receivers, 32 GPS satellites | Inference input | Retain elevation ≥ 10°, STEC in (0, 500] TECU and pierce points inside the study region. Ray endpoints at the domain boundary must lie on the top or bottom faces. |
| [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/) | 11 space weather inputs | Average five-minute variables in 30-minute windows. Interpolate hourly F10.7, Kp and Dst onto the same time grid. |
| [Meridian Project](https://dcstatus.meridianproject.ac.cn/) and WISS | Ionosonde supervision and held-out bottomside profiles | Retain peak heights of 150–600 km and critical frequencies of 2–15 MHz. Screen invalid heights and nonpositive densities. |
| [COSMIC-2 Level 2](https://doi.org/10.5065/T353-C093) | RO supervision and held-out topside profiles | Keep valid, positive densities at in-domain tangent points. Require at least 20% of the original points to survive. |
| [ESA Swarm](https://swarm-diss.eo.esa.int/) and [COSMIC-2 IVM](https://www.cosmic.ucar.edu/) | Independent orbital validation | Compare predictions along satellite tracks separately for each instrument. |

Align observations to 30-minute intervals. Exclude epochs with Kp > 6 and omit intervals missing required inputs from training. Assign **entire days** to training, validation and testing in a 7:2:1 ratio. Keep every instrument from a given day in the same partition. An exact numerical comparison requires the original day assignments.

### Generate the pretraining data

1. Generate [NeQuick](https://t-ict4d.ictp.it/nequick2) fields for 2020–2025 every 30 minutes on a 200 × 200 × 1,000 latitude–longitude–altitude grid.
2. Keep receiver positions fixed, sample satellite positions and integrate electron density along each straight ray in 0.5 km steps.
3. Augment the examples by scaling STEC and the field together by a factor in [0.5, 2], resampling satellite geometry and perturbing solar activity inputs. Apply each augmentation twice per epoch of observations.
4. Extract foF2, hmF2, B₀, foE and H₀ from the simulated profiles. The five maps are the pretraining targets for Iono-Trans.

### Train the two modules

The reported implementation used PyTorch with DataParallel on two NVIDIA Tesla V100 GPUs linked by NVLink. Both modules used AdamW with cosine annealing.

| Stage | Targets | Batch | Max epochs | Initial → minimum LR |
| --- | --- | ---: | ---: | --- |
| Iono-Dec | Simulated electron density profiles from five parameters | 8 | 50 | 3e−4 → 3e−5 |
| Iono-Trans | Five simulated parameter maps | 32 | 50 | 1e−4 → 1e−6 |
| Iono-Trans fine-tuning | Ionosonde parameters and RO densities | 32 | 30 | 1e−4 → 1e−6 |

Clip the decoder gradient norm at 1.0. Stop transformer pretraining after 15 epochs without improvement. During fine-tuning, freeze Iono-Dec and update Iono-Trans. Compare ionosonde parameters directly except H₀. Compare RO retrievals with decoded densities at the individual tangent points.

### Inference and comparison

At one epoch, supply ray endpoints, STEC, day of year, UT and space weather variables. Normalize endpoints by domain size, apply log(1 + STEC) in TECU and encode time with annual and diurnal sine/cosine pairs. The transformer estimates five maps. The fixed decoder reconstructs a vertical profile at each horizontal grid point. Ionosonde and RO supervision is unnecessary at inference.

For independent validation, sample the field along Swarm and IVM tracks. For profile validation, use only held-out days and separate the two sides of the F2 peak. Compare with the [reported results](#results).

</details>

[Model source](Codes) · [Original code snapshot](https://github.com/li-shutong/LEI-Net.github.io/tree/20f3afacd19dfbef469fdddc25bf393899fe4725/Codes) · [Website and credits](https://github.com/li-shutong/IONIC/blob/gh-pages/docs/site.md)
