# Reproducing the IONIC experiments

[Project overview](../README.md) · [中文介绍](../README_ZH.md) · [Interactive results](https://li-shutong.github.io/IONIC/#results)

## Install the implementation

[Model source](https://github.com/li-shutong/LEI-Net.github.io/tree/main/Codes) · [Pinned revision](https://github.com/li-shutong/LEI-Net.github.io/tree/20f3afacd19dfbef469fdddc25bf393899fe4725/Codes) · [Checkpoint requests](mailto:shuchangzhang@whu.edu.cn)

Run these commands in a fresh directory with Git and Python 3.12. The first clone provides the project documentation and checks. The second fetches the authors' implementation. For GPU training, install the [PyTorch build for your CUDA environment](https://pytorch.org/get-started/locally/) inside the virtual environment before installing the requirements.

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

Verified with Python 3.12 and PyTorch 2.8.0 on CPU. Expected shapes are `(1, 5, 100, 100)` for the maps and `(1, 100, 100, 100)` for density. The CPU check uses 32 synthetic rays and random weights. It checks tensor shapes and finite values through both modules. It does not estimate scientific accuracy.

## Prepare observations and checkpoints

The code release excludes data and weights. Request weights from [shuchangzhang@whu.edu.cn](mailto:shuchangzhang@whu.edu.cn). Follow the [source directory layout](https://github.com/li-shutong/LEI-Net.github.io/blob/20f3afacd19dfbef469fdddc25bf393899fe4725/Codes/README.md) and set `IONIC_DATA` to the absolute path of your prepared data. Paths below assume a POSIX shell.

```bash
cd ionic-source/Codes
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

## Evaluate trained weights

Place the fine-tuned transformer at `adap/checkpoints/best.pt` and the column decoder at `train/checkpoints/dec/column/best.pt`. Only load trusted checkpoints. Run from `ionic-source/Codes`.

```bash
python test.py --gpu-ids 0 --limit 2 --result adap/check_result.txt --edp-out adap/check_edp.txt
python test.py --gpu-ids 0
```

The full run writes five-parameter metrics to `adap/result.txt` and profile metrics to `adap/edp.txt`. It evaluates held-out profiles. Swarm and IVM require separate along-track matching.

## Train from scratch

With the simulated data and real observation splits prepared, run these commands in **a fresh checkout without checkpoints**. The example uses two visible GPUs.

```bash
python train_decoder.py --gpu-ids 0,1
python pretrain.py --gpu-ids 0,1
python finetune.py --gpu-ids 0,1
python test.py --gpu-ids 0
```

The three training stages write `train/checkpoints/dec/column/best.pt`, `train/checkpoints/link/best.pt` and `adap/checkpoints/best.pt`, respectively. Pretraining and fine-tuning accept `--resume-epoch N` after N completed epochs.

### Release defaults and study settings

The commands above use the pinned implementation's defaults. Record overrides and split manifests when comparing runs.

| Setting | Released scripts | Study protocol |
| --- | --- | --- |
| Kp filter | Exclude Kp ≥ 5 when available | Exclude Kp > 6 |
| Decoder | 30 epochs, batch 4 | Up to 50 epochs, batch 8 |
| Transformer pretraining | Batch 8 × 4 accumulation steps | Effective batch 32 |
| Fine-tuning | Batch 8 × 10 accumulation steps, initial LR 1e−5 | Batch 32, initial LR 1e−4 |

The implementation uses a 100 × 100 × 100 output grid. The 200 × 200 × 1,000 grid described below refers to generation of synthetic fields. Review the settings before comparing numerical results. Changing the data cutoff changes which observations can enter the split.

## Evaluate matched observations

From the IONIC project root (the directory containing tools/), using Python 3.8 or later, check the percentage reductions from the four reported pairs of RMSE values.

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

## Study protocol · Data sources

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
