# Reproducing the IONIC experiments

[Project overview](../README.md) · [中文介绍](../README_ZH.md) · [Interactive results](https://li-shutong.github.io/IONIC/#results)

The evaluation helper runs with Python 3.8+ and no external packages. Sections below describe the experimental protocol in the manuscript. Running the helper alone does not train IONIC or recover predictions from raw observations.

## Evaluate matched observations

From the repository root, check the percentage reductions from the four reported pairs of RMSE values.

```bash
python3 tools/rmse.py
```

For a calculation from scratch, prepare one CSV per test set. Each row must contain measurements and predictions at the **same time, location and altitude** in the same units. This example contains two synthetic points solely to test the calculation.

```bash
printf 'observed,nequick,ionic\n4,2,3\n6,8,7\n' > example.csv
python3 tools/rmse.py example.csv
```

Expected output

```text
2 points: NeQuick 2.000 | IONIC 1.000 | reduction 50.0%
```

For each model, the helper takes the square root of the mean of squared residuals, weighting every CSV row equally. It reports `100 × (1 − RMSE_IONIC / RMSE_NeQuick)`. Use densities in units of 10¹¹ electrons m⁻³ to match the displayed scale. If your data are in electrons m⁻³, divide each value by 10¹¹ first. Keep profile tests and satellite instruments separate. The helper assumes you have already performed matching, selection and quality control.

## Assemble the inputs

The study covers China and neighboring regions (3.55°–57.45° N, 83.12°–145.68° E) from 90 to 1,000 km. Observations span 2025.

| Data source | Role | Preparation |
| --- | --- | --- |
| National Earthquake Data Center, China · 251 receivers, 32 GPS satellites | Inference input | Retain elevation ≥ 10°, STEC in (0, 500] TECU and pierce points inside the study region. Ray endpoints at the domain boundary must lie on the top or bottom faces. |
| [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/) | 11 space weather inputs | Average five-minute variables in 30-minute windows. Interpolate hourly F10.7, Kp and Dst onto the same time grid. |
| [Meridian Project](https://dcstatus.meridianproject.ac.cn/) and WISS | Ionosonde supervision and held-out bottomside profiles | Retain peak heights of 150–600 km and critical frequencies of 2–15 MHz. Screen invalid heights and nonpositive densities. |
| [COSMIC-2 Level 2](https://doi.org/10.5065/T353-C093) | RO supervision and held-out topside profiles | Keep valid, positive densities at in-domain tangent points. Require at least 20% of the original points to survive. |
| [ESA Swarm](https://swarm-diss.eo.esa.int/) and [COSMIC-2 IVM](https://www.cosmic.ucar.edu/) | Independent orbital validation | Compare predictions along satellite tracks separately for each instrument. |

Align observations to 30-minute intervals. Exclude epochs with Kp > 6 and omit intervals missing required inputs from training. Assign **entire days** to training, validation and testing in a 7:2:1 ratio. Keep every instrument from a given day in the same partition. An exact numerical comparison requires the original day assignments.

## Generate the pretraining data

1. Generate [NeQuick](https://t-ict4d.ictp.it/nequick2) fields for 2020–2025 every 30 minutes on a 200 × 200 × 1,000 latitude–longitude–altitude grid.
2. Keep receiver positions fixed, sample satellite positions and integrate electron density along each straight ray in 0.5 km steps.
3. Augment the examples by scaling STEC and the field together by a factor in [0.5, 2], resampling satellite geometry and perturbing solar activity inputs. Apply each augmentation twice per epoch of observations.
4. Extract foF2, hmF2, B₀, foE and H₀ from the simulated profiles. The five maps are the pretraining targets for Iono-Trans.

## Train the two modules

The reported implementation used PyTorch with DataParallel on two NVIDIA Tesla V100 GPUs linked by NVLink. Both modules used AdamW with cosine annealing.

| Stage | Targets | Batch | Max epochs | Initial → minimum LR |
| --- | --- | ---: | ---: | --- |
| Iono-Dec | Simulated electron density profiles from five parameters | 8 | 50 | 3e−4 → 3e−5 |
| Iono-Trans | Five simulated parameter maps | 32 | 50 | 1e−4 → 1e−6 |
| Iono-Trans fine-tuning | Ionosonde parameters and RO densities | 32 | 30 | 1e−4 → 1e−6 |

Clip the decoder gradient norm at 1.0. Stop transformer pretraining after 15 epochs without improvement. During fine-tuning, freeze Iono-Dec and update Iono-Trans. Compare ionosonde parameters directly except H₀. Compare RO retrievals with decoded densities at the individual tangent points.

## Inference and comparison

At one epoch, supply ray endpoints, STEC, day of year, UT and space weather variables. Normalize endpoints by domain size, apply log(1 + STEC) in TECU and encode time with annual and diurnal sine/cosine pairs. The transformer estimates five maps. The fixed decoder reconstructs a vertical profile at each horizontal grid point. Ionosonde and RO supervision is unnecessary at inference.

For independent validation, sample the field along Swarm and IVM tracks. For profile validation, use only held-out days and separate the two sides of the F2 peak. Compare with the [reported results](../README.md#results).

The public site snapshot includes neither raw measurements nor the exact day list, trained checkpoints or training entry points. The protocol describes the study settings. Reproducing the full experiment requires these additional inputs or equivalent preprocessing and retraining.
