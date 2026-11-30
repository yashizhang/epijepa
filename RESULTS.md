# EpiJEPA study results

Snapshot at 2026-11-30 17:35 UTC. The resolved benchmark training manifest contains 1 collapsed, 15 completed, 6 diverged, 15 pending, 30 running. An additional 17 groups depend on earlier measurements. The run table includes every resolved configuration, seed, epoch count, failure reason and artifact path. [Per-run observations](evidence/runs.csv) · [Manifest](../artifacts/manifest.json)

## External reference results

| Measurement | Alignment | EpiJEPA | SIGReg |
|---|---:|---:|---:|
| CIFAR validation backbone, three seeds | 68.19 ± 0.43 | 77.55 ± 0.61 | 78.41 ± 0.22 |
| CIFAR official test backbone, three seeds | 68.50 ± 0.35 | 76.64 ± 0.36 | 77.53 ± 0.34 |
| Imagenette frozen validation backbone | 23.31 at 231 epochs | 87.16 at λ=0.1 and 87.67 at λ=0.2 | 90.22 at λ=0.02 |

These are published percentages. The reference CIFAR embedding covariance ranks are 58.4 for post-BN EpiJEPA and 24.7 for raw SIGReg. The original score-only EpiJEPA validation backbone reached 44.21 ± 0.63% on CIFAR with output BN and 37.35% on Imagenette. [Pinned reference results](https://github.com/the-puzzler/epijepa/blob/0d43616d8c362c97cbf431e6a1cc69a87545d17b/README.md)

## Reproduction of fixed controls

Alignment has 3/3 full-schedule CIFAR probe results, with validation accuracy 68.10 ± 0.79% and a -0.09 percentage-point difference from the published validation mean.
EpiJEPA has 3/3 full-schedule CIFAR probe results, with validation accuracy 77.65 ± 0.50% and a +0.10 percentage-point difference from the published validation mean.
SIGReg has 3/3 full-schedule CIFAR probe results, with validation accuracy 78.36 ± 0.71% and a -0.05 percentage-point difference from the published validation mean.
[Per-seed comparisons against the published validation table](evidence/reproduction.csv)

## Reference recipes on CIFAR-10

Alignment, EpiJEPA and the three candidates use non-affine output BatchNorm. SIGReg uses raw outputs. Accuracies refer to the backbone. Multiple seeds are summarized with the sample SD.

| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alignment | 0 | 0, 1, 2 | 68.10 ± 0.79 | 59.02 ± 0.67 | 7063.9579 ± 431.7720 | 14207581.8855 ± 1261071.2315 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.34 ± 0.00 |
| SIGReg | 10 | 0, 1, 2 | 78.36 ± 0.71 | 74.95 ± 0.43 | 60.2990 ± 0.8224 | 121186.4325 ± 5776.8352 | 24.63 ± 1.76 | 24.63 ± 1.76 | 0.34 ± 0.00 |
| EpiJEPA | 0.3 | 0, 1, 2 | 77.65 ± 0.50 | 74.27 ± 0.21 | 79.9208 ± 3.1792 | 160687.1350 ± 11340.5230 | 57.37 ± 1.98 | 57.40 ± 2.06 | 0.36 ± 0.00 |

## Standalone comparison on CIFAR-10

The loss receives raw head outputs in every arm. Backbone normalization is retained.

| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alignment | 0 | 0, 1, 2 | 39.67 ± 0.20 | 27.19 ± 1.43 | 0.0000 ± 0.0000 | 0.0002 ± 0.0001 | 47.04 ± 8.66 | 47.04 ± 8.66 | 0.34 ± 0.00 |
| SIGReg | 10 | 0, 1, 2 | 78.36 ± 0.71 | 74.95 ± 0.43 | 60.2990 ± 0.8224 | 121186.4325 ± 5776.8352 | 24.63 ± 1.76 | 24.63 ± 1.76 | 0.34 ± 0.00 |

## Imagenette transfer

Both comparisons share the raw projector. The selected result is exploratory and validation-selected.

Frozen validation measurements for the fixed controls and selected configurations are pending.

## Official CIFAR test

The global lock permits evaluations only after all potentially dependent CIFAR selections resolve.

No new official-test measurement is available.

## Candidate outcomes

### LocalEpi

The 4 full-schedule runs with agreement span 24.86%–28.92% frozen validation accuracy across the measured recipes and weights.
Across 4 completed seed-0 weights on cifar reference, the Spearman correlations of the final normalized score are backbone accuracy +0.60, raw trace +1.00, sample norm +0.80, covariance rank -0.80. These associations use the same validation sweep as selection.
Saved AdamW states contain nonfinite coordinates in 6 LocalEpi runs. The per-run table gives the observed epoch, number of affected moments and skipped optimizer steps. Full-schedule probe observations are retained when available.

### SliceEpi

No full-schedule frozen probe for SliceEpi is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.

### CondEpi

No full-schedule frozen probe for CondEpi is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.
6 configurations have recorded scientific failure flags. Their terminal reasons and observed metrics remain in the run table.

## Search accounting, ablations and incomplete work

Resolved training trial counts by stage are 1 (9), 2 (38), 4 (19), 4-only (1). The initial CIFAR candidate screen uses one seed per coefficient. The two best eligible configurations receive two further seeds. [Configuration groups](evidence/groups.csv) · [Validation selections and contingent slots](evidence/aggregate.json)

| Run | Status | Last complete epoch | Reason |
|---|---|---:|---|
| cifar-raw-align-w0-s2 | collapsed | 100 | Raw-head trace below the declared threshold |
| imagenette-raw-cond-w0.01-s0 | diverged | 14 | nonfinite objective in epoch 15, step 7 |
| imagenette-raw-cond-w0.02-s0 | diverged | 10 | nonfinite objective in epoch 11, step 10 |
| imagenette-raw-cond-w0.05-s0 | diverged | 1 | nonfinite objective in epoch 2, step 4 |
| imagenette-raw-cond-w0.1-s0 | diverged | 0 | nonfinite objective in epoch 1, step 27 |
| imagenette-raw-cond-w0.2-s0 | diverged | 0 | nonfinite objective in epoch 1, step 25 |
| imagenette-raw-cond-w1-s0-only | diverged | 0 | nonfinite objective in epoch 1, step 22 |

## Implementation checks and cost

FP64 directional derivatives cover each candidate and both halves of the held-out rollout. On CIFAR, a deterministic small-batch check reproduced calibration, one AdamW update and BatchNorm state for all three reference controls. A CPU continuation check reproduced the model, optimizer, calibration and RNG states exactly. [Candidate checks](evidence/candidate-validation.txt) · [Reference and resume checks](evidence/protocol-validation.txt)

On a real Imagenette CUDA continuation, the next image tensor, batch IDs, learning rates and scaler matched. The maximum next-loss difference was 0. The largest parameter or buffer difference after the update was 2.72e-06. [GPU replay evidence](evidence/imagenette-resume.json)

17 four-update real-data profiles have measurements at the prescribed input shapes. Their timings include startup and the first-step gradient diagnostic. [Pilot measurements](evidence/pilot_profiles.csv) · [Measured benchmark phase costs](evidence/cost.csv)

In the fixed synthetic check all three methods assigned a positive score to a constant input. This establishes a failure mode of the score and leaves trained-representation behavior to the benchmark measurements. [Scores and perturbation responses](evidence/synthetic.json)

The plots use seed 0. Where selection is pending, trajectory panels show β=0.1 or λ=0.05 for candidates. Spectrum legends give the last measured epoch. The cost and trajectory panels can include ongoing runs.

2 early failures lacked an original epoch checkpoint. Independent diagnostic replays reconstructed saved training state under the original configurations, capped at the original failure epoch. 0 repeated the nonfinite objective at the same update. Primary failure logs and replays have distinct artifact paths. [Replay inventory](evidence/failure_replays.csv)

The first Imagenette profiling job recorded 6 startup failures because its container lacked the Git executable. Reading the mounted checkout revision directly allowed the rerun to proceed. [Attempt log inventory](evidence/attempts.csv)

- [Pilot throughput](evidence/figures/pilot_throughput.png)
- [Validation accuracy](evidence/figures/validation_accuracy.png)
- [Variance rank](evidence/figures/variance_rank.png)
- [Scale behavior](evidence/figures/scale_behavior.png)
- [Covariance spectra](evidence/figures/covariance_spectra.png)
- [Training cost](evidence/figures/training_cost.png)

[Launch, resume, evaluation and regeneration commands](METHOD.md) · [Raw-feature trajectories](evidence/trajectories.csv) · [Losses, auxiliary learning curves and scale saturation](evidence/objectives.csv) · [Reference audit](REFERENCE_AUDIT.md)
