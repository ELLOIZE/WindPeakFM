# WindPeakFM

**Reward Alignment in Conditional Flow Matching for Probabilistic Forecasts of Wind Pressure Peaks**

How does reward alignment affect forecasts of simultaneous suction at multiple roof sensors? A conditional flow matching model uses two seconds of history at four sensors to generate the next two seconds of pressure. The peak is the maximum over time of the second-largest suction across the four sensors.

This repository contains the core experiment code and split metadata. Pressure records, processed arrays, model weights and experiment outputs are excluded. The synthetic demo runs without any of these files.

## Quick start without measurements

Use Python 3.11 in an isolated environment. From the repository root, run

```sh
python -m pip install torch==2.8.0
python -m pip install -r requirements.txt
python demo.py
```

The CPU demo creates temporary synthetic records, trains both FM stages for two updates each, runs all five methods, and checks that the resulting validation metrics are finite. It deletes the temporary files on exit. Demo scores have no scientific meaning.

## Run the wind-pressure experiment

Place the original **prepared** archive at `data/wind.npz`. The loader checks its SHA-256 against [data/manifest.json](data/manifest.json), which lists the sensor mapping, record IDs and splits. Each record is a float32 pressure array in Pa at 500 Hz, shaped (4, 15000) for source or (4, 30000) for target. The archive also contains two (4, 4, 5) edge feature arrays, `source_edges` and `target_edges`.

Data sources cited in the report are [ERIES-ProMoTWA, Vol. 1, S2.E1](https://doi.org/10.5281/zenodo.17882780) and [ERIES-TFCA, Vol. 2, S4.E3](https://doi.org/10.5281/zenodo.18702612). The original export metadata records a separate ProMoTWA identifier, 10.5281/zenodo.18432393. The Zenodo files require preprocessing. The historical `export_data.py` depends on external research directories and the local `transfer` module. A fresh clone alone cannot rebuild the prepared archive.

With the prepared archive and dependencies installed, run

```sh
python check.py cpu
python run.py --device cpu --smoke
python run.py --device auto
```

- The first command checks causality, transforms, sampler behavior, gradients and metrics.
- The smoke test uses seed 17, four updates per stage, eight samples and partial evaluation windows. Its outputs stay in `runs/smoke/`.
- The last command runs the full experiment in `runs/full/` using CUDA if available, otherwise CPU. To stop after validation, add `--validate-only`. Run again without this flag to continue. To start a separate run, use `--name new_run`.
- For NVIDIA GPUs, the alternative launchers `RUN_WINDOWS.bat full` and `bash run_linux.sh full` set up a local environment with the CUDA 12.6 PyTorch build.

## Protocol

| Stage | Records | Forecast windows |
| --- | ---: | ---: |
| Source FM pretraining | 14 | 742 |
| Target FM fine-tuning | 20 | 2,260 |
| Validation | 3 | 339 |
| Test at 60° and 90° | 12 | 1,356 |

[config.json](config.json) sets seeds 17, 29 and 43, 1,920 source updates, 1,280 target updates and 800 alignment updates with six windows and four paths per update. Evaluation uses 64 draws per window, 20 SDE transitions and matched noise across methods. Only training records define the 90th-percentile peak threshold. Baseline validation records determine the alarm cutoff before test evaluation.

| Code | Method |
| --- | --- |
| `sde` | Reference stochastic sampler |
| `am` | Adjoint matching with magnitude and timing rewards |
| `rl` | Policy gradient with leave-one-out baseline |
| `guide` | Learned sampling guidance at strength 1 |
| `am_peak` | Adjoint matching with magnitude reward only |

## Report coverage

After a full run, `python run.py --report-only` regenerates the core summaries and plots from saved evaluation files without retraining. Use `python run.py --smoke --report-only` for the short run.

| Report item | Files in `runs/full/` and scope |
| --- | --- |
| Table 2 | `summary.csv`, `by_seed.csv`, `by_trial.csv` and `by_angle.csv`. Multiply timing CRPS in seconds by 1,000 for milliseconds. |
| Figure 1 | `paired_ci.csv` and `paired.png`. The plot includes the magnitude-only arm and uses seconds. Intervals use 10,000 paired bootstrap replicates stratified by direction after averaging seeds within records. |
| Table 3 | `summary.csv` includes joint and magnitude-only AM. Timing-only AM and the 800-update FM control are outside this release. |
| Figure 2 and additional diagnostics | The strength sweep, excess CRPS at the 90th and 95th percentiles, peak CRPS decomposition and endpoint gradient analysis are outside this release. |
| Alarm evaluation | `frozen_policy.json` and `alarms.csv`. Alarm decisions are evaluated separately from distribution scores. |

Additional plots include `validation.png` and `example.png`. See `design.json` in the run directory for software versions, hardware, configuration and checksums. The repository covers part of the final report. The synthetic demo and short run do not validate the reported numerical results.
