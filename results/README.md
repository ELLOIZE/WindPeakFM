# Results and reproduction guide

These are aggregate outputs from the three-seed experiment. They contain no pressure time series, generated trajectories or weights. Run `python paper.py` from the repository root to check and plot the published summaries. To build a separate set from the measurements, follow the [full experiment instructions](../README.md#run-the-full-experiment).

## What each method changes

| Key | Condition | How the forecast is obtained |
| --- | --- | --- |
| `sde` | Baseline | Sample from the target FM model with the reference SDE |
| `am` | Joint adjoint matching | Align using magnitude and timing rewards |
| `rl` | Policy gradient | Use a leave-one-out reward baseline |
| `guide` | Guidance, λ = 1 | Apply the learned guidance during sampling |
| `am_peak` | Magnitude-only AM | Remove the timing reward |
| `am_time` | Timing-only AM | Remove the magnitude reward |
| `fm_more` | Additional FM | Continue the FM objective for 800 updates with the encoder frozen |
| `guide_half` | Guidance, λ = 0.5 | Reuse the learned guidance at half strength |
| `guide_double` | Guidance, λ = 2 | Reuse the learned guidance at twice the strength |

The first five conditions belong to the original run. The last four are exploratory. Guidance strength changes during sampling, so the two extra strengths do not require two new models.

## Where the numbers come from

| Paper item | Files | Interpretation |
| --- | --- | --- |
| Tables 2 and 3 | [Main methods](table2.csv), [controls](table3.csv), [unrounded scores](test_summary.csv) | Timing in ms in these tables and seconds in the unrounded data |
| Figure 1 | [Plot](figure1.png), [paired intervals](paired_ci.csv), [test records](test_by_trial.csv) | `delta` equals method minus reference. `trials_lower` counts records with lower scores. Bootstrap seed 1024 |
| Figure 2 | [Plot](figure2.png), [threshold sweep](thresholds.csv) | Five thresholds estimated on training data. Excess CRPS scores max(peak − threshold, 0) over all windows |
| Magnitude and waveform analysis | [Conditional scores](conditional.csv), [contributions](peak_contribution.csv), [direction](test_by_angle.csv) | The regular and extreme subsets contain 1,237 and 119 test windows. Their weighted contributions sum to the overall CRPS change |
| Timing sensitivity | [Terminal gradients](terminal_gradients.csv), [reference histogram](timing_reference.csv), [timing scores](timing_baselines.csv) | Gradients use four baseline draws for each of 2,260 training windows in each seed. `single_bin_99` measures concentration of temporal weights |
| Alarm policy | [Validation sweep](validation_cutoff_sweep.csv), [fixed rule](frozen_policy.json), [test counts](alarm_counts.csv) | The load threshold is in Pa. The alarm cutoff is applied to probabilities. A cutoff of 1.01 disables alarms |
| Alarm diagnostics | [By seed and record](alarm_ranking.csv), [seed averages](alarm_by_trial.csv) | `separable` checks whether the timely maximum beats every earlier probability for that record. It does not establish a shared cutoff across records |
| Verification | [Reference run](primary_verification.json), [nine conditions](verification.json) | 180 waveform cases checked separately. Peak and timing samples checked for 45,765 forecasts × 64 draws across both splits |

The seven test records with events are shared across methods and seeds. Repeated evaluations do not create independent events. Score intervals quantify variation among the 12 test records under resampling within direction.

| Split | Overall | By record | By seed | By direction | By seed and direction |
| --- | --- | --- | --- | --- | --- |
| Validation | [Mean](validation_summary.csv) | [Records](validation_by_trial.csv) | [Seeds](validation_by_seed.csv) | [Directions](validation_by_angle.csv) | [Both](validation_by_seed_angle.csv) |
| Test | [Mean](test_summary.csv) | [Records](test_by_trial.csv) | [Seeds](test_by_seed.csv) | [Directions](test_by_angle.csv) | [Both](test_by_seed_angle.csv) |

## Script order for the full run

After `python run.py --device auto`, [run_ablation.py](../run_ablation.py) executes these steps in order.

1. [verify_results.py](../verify_results.py) checks the five-condition run, re-scores waveform examples, reconstructs the validation cutoff and checks alarm decisions.
2. [ablation_train.py](../ablation_train.py) trains timing-only AM and the extra FM control from each target checkpoint.
3. [ablation_eval.py](../ablation_eval.py) replays all conditions with matched draws and checks the five original evaluations.
4. [ablation_report.py](../ablation_report.py) aggregates records, seeds and directions and computes paired contrasts, timing references, contributions and alarm rankings.
5. [ablation_thresholds.py](../ablation_thresholds.py) evaluates the training quantiles 0.80, 0.85, 0.90, 0.95 and 0.975.
6. [ablation_gradients.py](../ablation_gradients.py) measures how the terminal magnitude and timing losses respond to changes in the generated endpoint coefficients.
7. [verify_ablation.py](../verify_ablation.py) recomputes scores from the saved peak and time samples with an independent NumPy implementation.
8. [paper.py](../paper.py) rebuilds the final tables and figures using `runs/ablation/` as input.

The reference alarm files, validation sweep and primary audit are written to `runs/full/`. The published `primary_verification.json` is the reference run's `verification.json`. Other aggregate outputs come from `runs/ablation/`. All run directories stay local.
