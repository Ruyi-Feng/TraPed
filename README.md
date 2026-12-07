# Enhancing the accuracy and computational efficiency of vehicle trajectory prediction through cumulative motion residual decoding

Trajectory prediction in highly interactive scenarios, such as merge congested traffic conditions, is strongly related to vehicle trajectory planning and safety assurance. These scenarios are highly variable, thus requiring a high degree of real-time performance in trajectory prediction. Current models that accommodate complex scenarios inevitably complicate model modules and sacrifice computational efficiency.

The TraPed prediction model uses a lightweight decoder to predict motion corrections over consecutive time intervals and accumulates them onto a uniform reference value. Simultaneously, this decoder generates six candidate vehicle trajectories based on motion history, neighboring vehicles, and road geometry. The model generates all candidate trajectories at once, learns multiple candidate trajectories during training, and uses an uncertainty-aware scoring system to select the prediction result. It outperforms current well-known trajectory prediction models in complex interactive scenarios. It also brings a speedup of **2.45× to 9.39×**. The complete model only contains 2.04 million parameters.

## Model performance

The FP32 evaluation uses 8 s of history to predict 6 s of motion at 10 Hz. The full test set contains 10,964 windows, including 86 merging events and 2,834 congested windows. `minADE` and `minFDE` measure the best candidate for each metric. `mlADE`, `mlFDE`, and the three MAEs evaluate the highest-scored trajectory. Position errors are in metres and speed MAE is in m/s. Bold marks the lowest error in each test set.

**Proposed achieves the lowest selected-trajectory ADE and FDE in all three test sets.** On the full set, it improves mlADE by 1.54% and mlFDE by 4.16% relative to QCNet, which has the lowest full-set minimum displacement errors. Proposed has the lowest errors on all seven metrics in both merging and congestion.

| Test set | Model | minADE ↓ | minFDE ↓ | mlADE ↓ | mlFDE ↓ | Lateral MAE ↓ | Longitudinal MAE ↓ | Speed MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | **Proposed** | 0.7651 | 1.4153 | **1.6458** | **3.8242** | **0.2910** | **1.5619** | **1.2190** |
|  | CV | 3.2746 | 7.4087 | 3.2746 | 7.4087 | 1.3198 | 2.6654 | 1.5079 |
|  | LSTM | 1.0791 | 2.1770 | 2.2095 | 5.2498 | 0.4164 | 2.0875 | 1.3962 |
|  | Transformer | 1.6527 | 3.9584 | 1.7162 | 4.1274 | 0.3606 | 1.6061 | 1.2400 |
|  | CVAE | 1.3590 | 3.0193 | 2.3663 | 5.6645 | 0.9543 | 1.9467 | 1.3415 |
|  | RRB (adapted) | 1.4279 | 3.2641 | 2.1805 | 5.2132 | 0.5122 | 1.9853 | 1.3444 |
|  | LaneGCN | 0.7974 | 1.5358 | 1.8043 | 4.3390 | 0.4369 | 1.6625 | 1.4783 |
|  | HiVT | 0.7431 | 1.3920 | 1.8128 | 4.2778 | 0.3497 | 1.7037 | 1.2819 |
|  | QCNet | **0.7053** | **1.3335** | 1.6715 | 3.9903 | 0.3627 | 1.5623 | 1.2337 |
| Merging | **Proposed** | **0.9712** | **1.8307** | **1.8750** | **4.2680** | **0.6203** | **1.6300** | **1.4256** |
|  | CV | 4.3389 | 9.8127 | 4.3389 | 9.8127 | 2.4155 | 3.1559 | 1.8375 |
|  | LSTM | 1.3978 | 2.9410 | 2.7135 | 6.3921 | 0.7285 | 2.4768 | 1.7037 |
|  | Transformer | 2.0688 | 4.8158 | 2.1436 | 5.0060 | 0.6906 | 1.8851 | 1.4862 |
|  | CVAE | 1.8918 | 4.4147 | 3.0324 | 7.1601 | 1.8408 | 2.1120 | 1.5662 |
|  | RRB (adapted) | 1.7380 | 3.6140 | 2.3878 | 5.4713 | 0.9660 | 1.9670 | 1.5552 |
|  | LaneGCN | 1.1784 | 2.3819 | 2.4807 | 5.9349 | 0.9366 | 2.0605 | 1.8224 |
|  | HiVT | 1.1195 | 2.0991 | 2.3621 | 5.6188 | 0.8280 | 2.0534 | 1.5457 |
|  | QCNet | 1.0069 | 2.0381 | 2.1816 | 5.0772 | 0.7178 | 1.9007 | 1.5183 |
| Congested | **Proposed** | **0.5091** | **0.9327** | **1.2502** | **3.2288** | **0.1592** | **1.2153** | **0.6768** |
|  | CV | 2.1078 | 5.2593 | 2.1078 | 5.2593 | 0.4286 | 1.9853 | 0.9630 |
|  | LSTM | 0.6965 | 1.4100 | 1.6743 | 4.4163 | 0.2218 | 1.6236 | 0.8580 |
|  | Transformer | 1.3216 | 3.4118 | 1.3737 | 3.5656 | 0.1820 | 1.3321 | 0.7318 |
|  | CVAE | 0.9130 | 2.2077 | 1.8427 | 4.6231 | 0.4381 | 1.7185 | 0.8555 |
|  | RRB (adapted) | 1.2465 | 2.9317 | 2.1189 | 5.2057 | 0.2544 | 2.0727 | 0.9694 |
|  | LaneGCN | 0.6147 | 1.1805 | 1.6419 | 4.3142 | 0.2043 | 1.5990 | 0.9338 |
|  | HiVT | 0.6505 | 1.2061 | 1.8600 | 4.5528 | 0.1973 | 1.8172 | 0.8870 |
|  | QCNet | 0.5547 | 1.0274 | 1.4357 | 3.6730 | 0.1823 | 1.3970 | 0.7592 |

## Data format

Renminlu uses Ozone trajectory CSVs (see [Ozone trajectory data format](https://github.com/ZhilingResearch/Ozone/wiki/TrajectoryDataFormat)). ExpresswayA, FreewayC, and FreewayD use CitySim trajectory CSVs. Each row describes one vehicle in one frame. The Ozone input includes `frameNum`, `carId`, `laneId`, the vehicle center, and four bounding-box corners in both pixels and metres. The CitySim reader accepts the corresponding CitySim field names and converts coordinates to metres. Lane geometry is provided separately as NumPy `.npy` polygons.

Set the local data and map paths in [`configs/multisite_renminlu_v4_joint_prior.yaml`](configs/multisite_renminlu_v4_joint_prior.yaml). For Renminlu, place `line_pos.npy` and the reference image in the configured site directory so the preparation script can build the lane polygons. The shared cache resamples the recordings to 10 Hz and contains 75,979 windows across train, validation, and test.

Ubiquitous Traffic Eye data is available for [download on UTE](http://seutraffic.com/#/download). If you are interested in using this data, please cite our paper [Ubiquitous Traffic Eyes: trajectory dataset focus on multiple traffic states and state transition on urban expressways](https://www.tandfonline.com/doi/abs/10.1080/19427867.2025.2559276).

CitySim data can be obtained through existing email applications or by registering online on the [Ozone website](https://ozone.zhilingtech.com/).

## Training and testing

From the repository root, activate the PyTorch environment and run the stages you need in PowerShell. The launchers also accept a Python executable through `TRAPED_PYTHON`.

```powershell
conda activate torch231
$env:TRAPED_PYTHON = (Get-Command python).Source

.\script\run_renminlu_v4_joint_prior.ps1 -Stage Prepare
.\script\run_cumulative_top3_loss.ps1 -Stage Train
.\script\run_cumulative_top3_loss.ps1 -Stage Evaluate
```

`Prepare` audits the Renminlu input and builds the shared four-site cache. `Train` runs the final K6 recipe. `Evaluate` loads the best validation checkpoint and writes validation and test results. The cache and the `top3loss-full-cumulative6` run are under `outputs/MultiSiteRenminluV4/`. The Python entry points are `trapred.train` and `trapred.evaluate`.

To recompute the seven-metric paper table, use the study checkpoints and the matching merging and congested case manifests from the standard and formal K6 evaluations. The case-selection launchers are [`run_merge_only_evaluation.ps1`](script/run_merge_only_evaluation.ps1) and [`run_congested_only_evaluation.ps1`](script/run_congested_only_evaluation.ps1). The table evaluator uses the fixed QCNet epoch-27 checkpoint.

```powershell
python -m trapred.eval.evaluate_top1_diagnostics --output-dir outputs/MultiSiteRenminluV4/paper_test
```

## Baselines

Run these launchers after preparing the shared cache. For the shared runner, add `-EvaluateOnly` to test existing checkpoints. For the dedicated QCNet and RRB runners, use `-Stage Evaluate` to test saved runs. Their scenario evaluations use the shared baseline results and the standard and formal K6 case reports. Use the study reports or run the shared baselines first, then generate the reports with the two case-selection launchers. The formal reports use `-OutputDir` with `outputs/MultiSiteRenminluV4/merge_only_test_formal_k6` and `outputs/MultiSiteRenminluV4/congested_only_test_formal_k6`, respectively.

| Baseline | PowerShell command |
| --- | --- |
| CV | `.\script\run_8s6s_baselines.ps1 -Models cv -EvaluateOnly` |
| LSTM | `.\script\run_8s6s_baselines.ps1 -Models lstm` |
| Transformer | `.\script\run_8s6s_baselines.ps1 -Models transformer` |
| CVAE | `.\script\run_8s6s_baselines.ps1 -Models cvae` |
| RRB | `.\script\run_rrb_adapted.ps1 -Stage All` |
| LaneGCN | `.\script\run_8s6s_baselines.ps1 -Models lanegcn` |
| HiVT | `.\script\run_8s6s_baselines.ps1 -Models hivt` |
| QCNet | `.\script\run_qcnet_baseline.ps1 -Stage All` |

For a fresh RRB run alongside a saved experiment, append `-RunName rrb-adapted-reproduction`. The paper table reads the study checkpoint from the default run directory.

## Inference speed

Benchmark the four models timed in the paper on the same GPU-resident inputs. The paper uses FP32, 256 test scenes, batches of eight, three repeats, and ten warmup batches per repeat on an NVIDIA GeForce RTX 4070 SUPER. The timing includes model-side adapters and graph construction.

```powershell
python -m trapred.eval.benchmark_inference --models Proposed HiVT LaneGCN QCNet `
  --batch-size 8 --samples-per-site 64 --repeats 3 --warmup-batches 10
```

The benchmark writes latency, throughput, and checkpoint metadata under `outputs/MultiSiteRenminluV4/inference_benchmarks/`. In the paper run, Proposed took **7.25 ms per batch** (0.906 ms per sample), giving a **2.45× to 9.39×** speedup over the three timed baselines.
