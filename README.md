# WindPeakFM

**Reward Alignment in Conditional Flow Matching for Probabilistic Forecasts of Wind Pressure Peaks**

Can a model that predicts a pressure waveform also forecast the largest simultaneous suction at multiple roof sensors? We use two seconds of history from four sensors to sample the next two seconds. At each instant we take the second-largest suction across the four sensors, then find its maximum over time. This requires at least two sensors to register strong suction together.

**Adjoint matching (AM) reduced peak magnitude CRPS by 5.35%** across 12 held-out wind-tunnel records. Most of that gain came from the magnitude reward. Forecast calibration and alarm timing remain limitations.

[Main comparison](results/table2.csv) · [Ablations](results/table3.csv) · [All nine conditions](results/test_summary.csv) · [Full results index](results/README.md) · [Data preparation](data/README.md)

## Reproduce the paper tables and figures

Run these commands from the repository root in a fresh Python environment. This path uses the included aggregate results. It requires no PyTorch, GPU, downloads of pressure records or saved models.

```sh
python -m pip install -r requirements.txt
python paper.py
```

[paper.py](paper.py) checks the nine summary rows against 108 method-by-record rows, recomputes 140 paired confidence intervals and checks the primary threshold scores. It writes Tables 2 and 3 as CSV and Figures 1 and 2 as PDF and PNG in `paper_output/`. Timing scores in the source CSVs are in seconds and appear in milliseconds in the paper. Rebuilding the figures checks the reported aggregates. The [full experiment](#run-the-full-experiment) also checks individual draws and waveform examples.

## Main comparison

**Table 2.** Mean scores on 12 test records and three seeds. Lower is better in all four columns. CRPS scores the predictive distribution of a scalar. The energy score (ES) assesses the whole waveform. The Brier score evaluates exceedance probabilities.

| Method | Magnitude CRPS (Pa) | Timing CRPS (ms) | Waveform ES (Pa) | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Baseline SDE | 9.324 | 352.23 | 9.008 | 0.05751 |
| Adjoint matching | **8.826** | 351.14 | **8.968** | **0.05386** |
| Policy gradient | 9.144 | 351.96 | 8.998 | 0.05716 |
| Guidance (λ = 1) | 9.078 | **350.92** | 8.989 | 0.05802 |

![Figure 1. Changes from baseline for the three alignment methods. Negative values favor alignment.](results/figure1.png)

**Figure 1.** Points are paired mean differences from the baseline SDE. Bars show 95% percentile intervals. We averaged seeds within each record, then resampled six records per wind direction in 10,000 paired bootstrap replicates. AM lowered magnitude CRPS on all 12 records. Its mean change was −0.498 Pa (95% interval −0.527 to −0.470 Pa). The [paired estimates](results/paired_ci.csv) include all three methods and the additional comparisons.

## What explains the improvement?

**Table 3.** Each change is relative to the same baseline, computed before rounding. The two single-term rewards retain their original coefficients.

| Training condition | Magnitude CRPS (Pa) | Δ (Pa) | Timing CRPS (ms) | Δ (ms) | ES (Pa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AM, both terms | 8.8259 | −0.498 | 351.14 | −1.10 | 8.9683 |
| AM, magnitude only | 8.8222 | −0.502 | 351.45 | −0.78 | 8.9678 |
| AM, timing only | 9.3326 | +0.008 | 352.20 | −0.03 | 9.0114 |
| Additional FM | 9.2676 | −0.057 | 352.25 | +0.02 | 9.0078 |

- **Reward choice.** Magnitude alone produced almost the same gain as joint AM. The timing-only effect on timing CRPS was −0.03 ms (95% interval −0.33 to +0.29 ms). A single time bin took at least 99% of the soft peak weight in 29.2% of [27,120 baseline training draws](results/terminal_gradients.csv). This can make the timing reward insensitive to small changes in peak height.
- **Additional training.** The extra FM control used the same windows, learning rate and 800 updates as AM. Four FM interpolation points and four 20-step AM trajectories have different computational costs. Joint AM beat this control on magnitude CRPS for all 12 records.
- **Source of the gain.** The mean absolute distance from observed peaks fell by 0.546 Pa. Half the mean distance between generated peaks also fell, offsetting 0.048 Pa of that gain in the CRPS calculation. See [the two terms](results/test_summary.csv) and [contributions by subset](results/peak_contribution.csv).

![Figure 2. Higher guidance strength lowers magnitude CRPS but raises excess CRPS.](results/figure2.png)

**Figure 2.** Raising guidance strength from 0.5 to 2 improved average magnitude CRPS from 9.198 to 8.852 Pa. Excess CRPS worsened from 0.9730 to 0.9804 Pa. Excess is the positive part of peak suction above **114.27 Pa**, the 90th percentile of target training peaks. Both scores use all test windows. The [threshold sweep](results/thresholds.csv) covers five training quantiles.

**High loads and wind direction.** The 119 exceedance windows account for 42.7% of AM's overall magnitude CRPS gain. Raising the threshold to the training 95th percentile (138.18 Pa) leaves only 18 exceedance windows. The AM interval for the excess CRPS change then includes zero. The [direction breakdown](results/test_by_angle.csv) shows that AM improved waveform ES by 0.0794 Pa at 60° and worsened it by 0.0005 Pa at 90°.

**Alarm limitations.** AM assigned a mean exceedance probability of 3.19% against 8.78% observed (119 of 1,356 windows). Its central 80% interval covered 37.4% of peak magnitudes. A record-level event starts at the first of two consecutive 0.25-second intervals with an exceedance. A timely first alarm must precede onset by 0.5–1.5 seconds. No baseline cutoff gave a timely first alarm for the single validation event. The [frozen policy](results/frozen_policy.json) therefore used 1.01 to disable alarms. All four primary methods missed the [same seven test events](results/alarm_counts.csv) under that rule. Deployment would require separate probability calibration and alarm-policy validation on more events.

The timing-only reward, additional FM control and guidance sweep reuse the test set and are exploratory. The threshold and gradient diagnostics also describe this experiment. They were not used to select the reported checkpoint or alarm cutoff.

## Run the full experiment

**Optional CPU demo.** In the environment above, install PyTorch and run the short synthetic example. It trains both FM stages, exercises all nine conditions and checks for finite scores. It uses temporary files and provides no evidence about forecast quality.

```sh
python -m pip install torch==2.8.0
python demo.py
```

**Real measurements.** Follow [data preparation](data/README.md) to build the verified local panel from Zenodo. The repository excludes raw measurements, the processed panel and model weights. From a clean checkout with the default [configuration](config.json), run

```sh
python export_data.py --check-only
python check.py cpu
python run.py --device cpu --smoke
python run.py --device auto
python run_ablation.py
```

The first three commands check the inputs, numerical routines and a short end-to-end run in `runs/smoke/`. The full reference run uses CUDA when available and saves checkpoints in `runs/full/`. Use `--validate-only` to pause before testing and repeat without the flag to resume. `python run.py --report-only` regenerates the five-condition reference report. The Windows and Linux launchers also run this reference stage in full mode.

[run_ablation.py](run_ablation.py) expects the default full run. It checks the original evaluation, trains both additional controls, evaluates all nine conditions with matched noise, computes diagnostics, verifies saved draws and writes regenerated tables and figures to `runs/ablation/paper/`. Each stage and its outputs are listed in the [reproduction guide](results/README.md#script-order-for-the-full-run). It leaves the published files in `results/` unchanged. Use the same code, device type and environment throughout. If upgrading from the earlier release, use a fresh run directory because the input checks and source identifiers changed.

| Stage | Wind | Records | Length per record | Forecast windows |
| --- | --- | ---: | ---: | ---: |
| Source FM pretraining | Background | 14 | 30 s | 742 |
| Target FM fine-tuning | 0°, 30°, 45° | 20 | 60 s | 2,260 |
| Validation | One per target training direction | 3 | 60 s | 339 |
| Test | Six each at 60° and 90° | 12 | 60 s | 1,356 |

Two-second forecast windows overlap and start every 0.5 seconds. Alarm decisions also use intermediate origins at 0.25-second spacing. Seeds are 17, 29 and 43. Each model receives 1,920 source updates and 1,280 target updates. Alignment uses 800 updates with six windows and four paths per update. Evaluation uses 64 draws per window and 20 SDE transitions. The test comparison weights records and seeds equally.

The installation example targets Python 3.11. The archived experiment used Python 3.12.14, PyTorch 2.7.1 with CUDA 12.8, NumPy 2.5.4 and SciPy 1.18.1. Exact retraining results can vary across numerical libraries and hardware. Each new run records its own environment and checksums in `design.json`.
