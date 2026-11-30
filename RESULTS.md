# EpiJEPA study results

All 114 scheduled training trials reached a terminal outcome. 101 reached the full epoch budget and produced frozen probes, including 16 with nonfinite optimizer state. The other 13 ended early. Terminal classifications are 3 collapsed, 82 completed, 29 diverged. The validation lock authorized 27 official CIFAR evaluations. [Per-run observations](evidence/runs.csv) · [Manifest](../artifacts/manifest.json)

[Independent trial, selection and checkpoint audit](evidence/completion.json) · [Update budgets and source integrity](evidence/study-audit.json) · [Experiment revision for each run](evidence/code_provenance.csv)

None of the three candidate scores sustained both multidimensional head outputs and competitive frozen probes across the two architectures. SliceEpi was the strongest eligible candidate. With output BatchNorm it reached 55.77% on the official CIFAR test, compared with 68.69% for alignment. Both heads had effective rank near one. On raw CIFAR it reached 38.59%, compared with 75.28% for retuned EpiJEPA. On Imagenette its best frozen validation probe reached 19.77%, compared with 30.50% for matched alignment and 89.89% for SIGReg. Every candidate calibration passed at the prescribed initial settings. The 88.89% threshold for extra Imagenette seeds was never reached, so the transfer results are single-seed observations.

Raw-output CIFAR alignment illustrates why variance and covariance rank must be read together. Its mean raw-head rank was 47.04 out of 64, with mean absolute trace 7.80 × 10⁻⁸. Zero of three seeds fell below 10⁻⁵ of initial trace, one fell below the declared 10⁻⁴ threshold and all three fell below 10⁻³. In the reference recipes, the selected candidate heads retained substantial variance along essentially one direction. [Collapse-threshold sensitivity](evidence/collapse_sensitivity.csv)

## External reference results

| Measurement | Alignment | EpiJEPA | SIGReg |
|---|---:|---:|---:|
| CIFAR validation backbone, three seeds | 68.19 ± 0.43 | 77.55 ± 0.61 | 78.41 ± 0.22 |
| CIFAR official test backbone, three seeds | 68.50 ± 0.35 | 76.64 ± 0.36 | 77.53 ± 0.34 |
| Imagenette frozen validation backbone | 23.31 at 231 epochs | 87.16 at λ=0.1 and 87.67 at λ=0.2 | 90.22 at λ=0.02 |

These are published percentages. The reference CIFAR embedding covariance ranks are 58.4 for post-BN EpiJEPA and 24.7 for raw SIGReg. The original score-only EpiJEPA validation backbone reached 44.21 ± 0.63% on CIFAR and 37.35% on Imagenette. The saved CIFAR ablation summary does not independently identify its output-normalization flag. [Pinned reference results](https://github.com/the-puzzler/epijepa/blob/0d43616d8c362c97cbf431e6a1cc69a87545d17b/README.md)

## Reproduction of fixed controls

Alignment has 3/3 full-schedule CIFAR probe results, with validation accuracy 68.10 ± 0.79% and a -0.09 percentage-point difference from the published validation mean.
EpiJEPA has 3/3 full-schedule CIFAR probe results, with validation accuracy 77.65 ± 0.50% and a +0.10 percentage-point difference from the published validation mean.
SIGReg has 3/3 full-schedule CIFAR probe results, with validation accuracy 78.36 ± 0.71% and a -0.05 percentage-point difference from the published validation mean.
[Per-seed comparisons against the published validation table](evidence/reproduction.csv)

On all 5,000 validation examples, the original covariance-rank calculation on the loss input gives Alignment 1.00 ± 1.12e-06, EpiJEPA 58.38 ± 1.52, SIGReg 24.76 ± 1.78. EpiJEPA and alignment use post-BatchNorm embeddings, and SIGReg uses raw embeddings. The raw-head and loss-input ranks in the comparison tables use the fixed 2,048-example diagnostic set.

## Reference recipes on CIFAR-10

Alignment, EpiJEPA and the three candidates use non-affine output BatchNorm. SIGReg uses raw outputs. Accuracies refer to the backbone. Multiple seeds are summarized with the sample SD.

| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alignment | 0 | 0, 1, 2 | 68.10 ± 0.79 | 59.02 ± 0.67 | 7063.9579 ± 431.7720 | 1.42e+07 ± 1.26e+06 | 1.00 ± 8.97e-07 | 1.00 ± 9.06e-07 | 0.34 ± 1.95e-03 |
| SIGReg | 10 | 0, 1, 2 | 78.36 ± 0.71 | 74.95 ± 0.43 | 60.2990 ± 0.8224 | 121186.4325 ± 5776.8352 | 24.63 ± 1.76 | 24.63 ± 1.76 | 0.34 ± 1.00e-03 |
| EpiJEPA | 0.3 | 0, 1, 2 | 77.65 ± 0.50 | 74.27 ± 0.21 | 79.9208 ± 3.1792 | 160687.1350 ± 11340.5230 | 57.37 ± 1.98 | 57.40 ± 2.06 | 0.36 ± 6.68e-04 |
| LocalEpi | 1 | 0, 1, 2 | 33.59 ± 1.02 | 29.47 ± 1.06 | 14063.1745 ± 11054.7903 | 2.78e+07 ± 2.16e+07 | 1.00 ± 1.71e-04 | 1.00 ± 1.73e-04 | 0.38 ± 3.81e-03 |
| SliceEpi | 0.003 | 0, 1, 2 | 55.61 ± 0.97 | 43.33 ± 1.28 | 4486.1473 ± 620.9848 | 9.02e+06 ± 1.32e+06 | 1.00 ± 6.67e-05 | 1.00 ± 6.41e-05 | 0.38 ± 2.47e-03 |
| CondEpi | 0.3 | 0, 1, 2 | 32.77 ± 3.69 | 24.57 ± 1.36 | 162.1553 ± 73.6231 | 323104.5287 ± 136353.0642 | 1.00 ± 3.52e-04 | 1.00 ± 3.63e-04 | 0.40 ± 3.17e-03 |

## Standalone comparison on CIFAR-10

The loss receives raw head outputs in every arm. Backbone normalization is retained.

| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alignment | 0 | 0, 1, 2 | 39.67 ± 0.20 | 27.19 ± 1.43 | 7.80e-08 ± 3.31e-08 | 1.57e-04 ± 6.79e-05 | 47.04 ± 8.66 | 47.04 ± 8.66 | 0.34 ± 1.76e-03 |
| SIGReg | 10 | 0, 1, 2 | 78.36 ± 0.71 | 74.95 ± 0.43 | 60.2990 ± 0.8224 | 121186.4325 ± 5776.8352 | 24.63 ± 1.76 | 24.63 ± 1.76 | 0.34 ± 1.00e-03 |
| EpiJEPA | 0.3 | 0, 1, 2 | 76.49 ± 0.49 | 73.59 ± 0.48 | 47.8918 ± 6.2695 | 95945.7351 ± 9329.0667 | 26.28 ± 5.98 | 26.28 ± 5.98 | 0.36 ± 7.75e-04 |
| LocalEpi | No eligible weight | — | — | — | — | — | — | — | — |
| SliceEpi | 0.3 | 0, 1, 2 | 38.53 ± 1.14 | 26.88 ± 0.90 | 16342.2672 ± 27689.0733 | 3.39e+07 ± 5.75e+07 | 1.00 ± 5.62e-05 | 1.00 ± 5.62e-05 | 0.38 ± 2.53e-03 |
| CondEpi | No eligible weight | — | — | — | — | — | — | — | — |

## CIFAR validation search

The first table gives seed-0 frozen backbone percentages. The 0.003 and 3 rows contain only boundary extensions. A numerical failure after 100 epochs keeps its measured probe and status. Early failures show the first unfinished epoch.

| β | LocalEpi BN | SliceEpi BN | CondEpi BN | LocalEpi RAW | SliceEpi RAW | CondEpi RAW | EpiJEPA RAW |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | — | 56.26 | — | — | — | — | — |
| 0.01 | 28.92 | 49.40 | 34.86 | 33.40 | 34.86 | failed e3 | 39.28 |
| 0.03 | 27.62 | 45.82 | 34.34 | 30.86 (diverged) | 28.42 | failed e1 | 73.70 |
| 0.1 | 24.86 | 38.26 | 35.32 | 28.58 (diverged) | 40.64 | failed e13 | 76.18 |
| 0.3 | 27.08 | 33.20 | 35.38 | 27.48 (diverged) | 38.58 | failed e1 | 77.02 |
| 1 | 32.44 | 26.90 | 28.52 | 36.48 | 22.40 | failed e1 | 76.50 |
| 3 | 33.32 | — | — | 32.16 (diverged) | — | — | — |

The confirmation means require three eligible seeds. The selected row has the highest three-seed mean in its comparison.

| Head | Method | β | Seed 0 % | Seed 1 % | Seed 2 % | Mean ± SD % | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| bn | LocalEpi | 1 | 32.44 | 34.38 | 33.94 | 33.59 ± 1.02 | selected |
| bn | LocalEpi | 3 | 33.32 | 32.02 | 34.06 | 33.13 ± 1.03 | eligible |
| bn | SliceEpi | 0.003 | 56.26 | 56.08 | 54.50 | 55.61 ± 0.97 | selected |
| bn | SliceEpi | 0.01 | 49.40 | 48.28 | 48.24 | 48.64 ± 0.66 | eligible |
| bn | CondEpi | 0.1 | 35.32 | 32.94 | 29.50 | 32.59 ± 2.93 | eligible |
| bn | CondEpi | 0.3 | 35.38 | 34.38 | 28.54 | 32.77 ± 3.69 | selected |
| raw | LocalEpi | 0.01 | 33.40 | 33.32 | 24.94 (diverged) | — | ineligible |
| raw | LocalEpi | 1 | 36.48 | 30.64 (diverged) | 34.48 (diverged) | — | ineligible |
| raw | SliceEpi | 0.1 | 40.64 | 37.44 | 32.82 | 36.97 ± 3.93 | eligible |
| raw | SliceEpi | 0.3 | 38.58 | 39.64 | 37.36 | 38.53 ± 1.14 | selected |
| raw | EpiJEPA | 0.3 | 77.02 | 76.40 | 76.06 | 76.49 ± 0.49 | selected |
| raw | EpiJEPA | 1 | 76.50 | 76.60 | 76.22 | 76.44 ± 0.20 | eligible |

## Imagenette transfer

Both comparisons share the raw projector. The selected result is exploratory and validation-selected.

| Method | Weight | Seeds | Frozen validation % | 20-NN % | Raw trace | Raw trace / init | Raw covariance rank | Loss-input rank | Training GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Alignment | 0 | 0 | 30.50 | 23.41 | 4.21e-11 | 5.65e-09 | 1.01 | 1.01 | 2.83 |
| SIGReg | 0.02 | 0 | 89.89 | 89.76 | 13.4939 | 1811.3099 | 15.77 | 15.77 | 2.82 |
| EpiJEPA | 0.1 | 0 | 87.59 | 85.89 | 9.2193 | 1237.5280 | 15.04 | 15.04 | 3.14 |
| EpiJEPA | 0.2 | 0 | 86.39 | 85.15 | 21.1689 | 2841.5455 | 15.05 | 15.05 | 3.13 |
| LocalEpi | No eligible weight | — | — | — | — | — | — | — | — |
| SliceEpi | 0.01 | 0 | 19.77 | 18.73 | 2.07e+06 | 2.78e+08 | 1.35 | 1.35 | 2.83 |
| CondEpi | No eligible weight | — | — | — | — | — | — | — | — |

The final online and frozen columns require the full 800 epochs. The highest observed online accuracy uses the available complete epochs. Its epoch appears in parentheses. The frozen backbone probe determines selection.

| Method | λ or objective | Seed | Status | Epochs | Final online % | Highest online % (epoch) | Frozen validation % | 20-NN % |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Alignment | 0 | 0 | collapsed | 800 | 20.84 | 26.19 (769) | 30.50 | 23.41 |
| SIGReg | 0.02 | 0 | completed | 800 | 90.11 | 90.93 (780) | 89.89 | 89.76 |
| EpiJEPA | 0.1 | 0 | completed | 800 | 85.32 | 86.50 (724) | 87.59 | 85.89 |
| EpiJEPA | 0.2 | 0 | completed | 800 | 85.20 | 85.91 (721) | 86.39 | 85.15 |
| LocalEpi | 0.01 | 0 | diverged | 800 | 14.42 | 21.89 (9) | 22.85 | 24.48 |
| LocalEpi | 0.02 | 0 | diverged | 800 | 16.76 | 21.07 (684) | 21.45 | 20.51 |
| LocalEpi | 0.05 | 0 | diverged | 800 | 15.24 | 18.47 (774) | 20.82 | 19.54 |
| LocalEpi | 0.1 | 0 | diverged | 800 | 13.61 | 15.97 (629) | 21.53 | 19.80 |
| LocalEpi | 0.2 | 0 | diverged | 800 | 16.71 | 19.03 (442) | 19.64 | 19.52 |
| LocalEpi | score only | 0 | diverged | 800 | 15.06 | 16.48 (704) | 18.27 | 20.74 |
| SliceEpi | 0.01 | 0 | completed | 800 | 10.17 | 17.17 (1) | 19.77 | 18.73 |
| SliceEpi | 0.02 | 0 | collapsed | 800 | 9.10 | 12.05 (6) | 18.11 | 16.92 |
| SliceEpi | 0.05 | 0 | completed | 800 | 14.62 | 17.89 (694) | 15.59 | 12.54 |
| SliceEpi | 0.1 | 0 | completed | 800 | 9.94 | 12.79 (176) | 17.32 | 16.51 |
| SliceEpi | 0.2 | 0 | completed | 800 | 10.62 | 14.39 (542) | 13.07 | 11.77 |
| SliceEpi | score only | 0 | completed | 800 | 12.66 | 14.37 (700) | 17.22 | 15.97 |
| CondEpi | 0.01 | 0 | diverged | 14 | — | 22.32 (13) | — | — |
| CondEpi | 0.02 | 0 | diverged | 10 | — | 21.99 (8) | — | — |
| CondEpi | 0.05 | 0 | diverged | 1 | — | 9.94 (1) | — | — |
| CondEpi | 0.1 | 0 | diverged | 0 | — | — | — | — |
| CondEpi | 0.2 | 0 | diverged | 0 | — | — | — | — |
| CondEpi | score only | 0 | diverged | 0 | — | — | — | — |

The upstream Imagenette rank uses coordinate-standardized backbone features from the training set. The raw backbone and head ranks below use 2,048 fixed validation images in evaluation mode.

| Control | λ | Seed | Standardized training backbone rank | Raw validation backbone rank | Raw validation head rank |
|---|---:|---:|---:|---:|---:|
| Alignment | 0 | 0 | 1.80 | 1.22 | 1.01 |
| SIGReg | 0.02 | 0 | 37.57 | 30.16 | 15.77 |
| EpiJEPA | 0.1 | 0 | 28.13 | 23.09 | 15.04 |
| EpiJEPA | 0.2 | 0 | 25.41 | 21.52 | 15.05 |

## Official CIFAR test

The global lock permits evaluations only after all potentially dependent CIFAR selections resolve.

Each seed column gives the frozen backbone validation / official test percentages. Aggregates use the sample SD across seeds. The raw SIGReg control serves both CIFAR comparisons.

| Head | Method | β | Seed 0 | Seed 1 | Seed 2 | Official backbone % | Official 20-NN % |
|---|---|---:|---:|---:|---:|---:|---:|
| bn | Alignment | 0 | 68.26 / 68.87 | 68.80 / 68.81 | 67.24 / 68.38 | 68.69 ± 0.27 | 59.37 ± 0.55 |
| bn | EpiJEPA | 0.3 | 78.22 / 76.83 | 77.42 / 76.26 | 77.30 / 76.61 | 76.57 ± 0.29 | 73.58 ± 0.20 |
| raw | SIGReg | 10 | 77.94 / 77.80 | 77.96 / 77.57 | 79.18 / 78.02 | 77.80 ± 0.23 | 74.32 ± 0.19 |
| raw | Alignment | 0 | 39.64 / 39.94 | 39.48 / 39.97 | 39.88 / 40.23 | 40.05 ± 0.16 | 28.21 ± 1.70 |
| bn | LocalEpi | 1 | 32.44 / 33.04 | 34.38 / 35.48 | 33.94 / 35.14 | 34.55 ± 1.32 | 30.17 ± 1.55 |
| bn | CondEpi | 0.3 | 35.38 / 34.05 | 34.38 / 34.59 | 28.54 / 28.87 | 32.50 ± 3.16 | 25.18 ± 1.96 |
| raw | SliceEpi | 0.3 | 38.58 / 38.37 | 39.64 / 39.77 | 37.36 / 37.64 | 38.59 ± 1.08 | 27.47 ± 0.59 |
| raw | EpiJEPA | 0.3 | 77.02 / 75.46 | 76.40 / 75.55 | 76.06 / 74.82 | 75.28 ± 0.40 | 72.74 ± 0.23 |
| bn | SliceEpi | 0.003 | 56.26 / 56.88 | 56.08 / 55.86 | 54.50 / 54.57 | 55.77 ± 1.16 | 44.51 ± 1.17 |

## Candidate outcomes

### LocalEpi

LocalEpi maintained absolute variance on CIFAR with output BatchNorm. At the selected β=1 the raw-head trace grew to 2.78 × 10⁷ times initialization, and almost all of that variation occupied one direction. The mean normalized reward reached 580. Both raw-output finalists developed infinite AdamW second moments on at least one confirmation seed.

On Imagenette, all five weights completed 28,800 optimizer steps, with 37,979 to 838,859 nonfinite second-moment coordinates at the end. Their final raw traces ranged from 1.95 to 640 times initialization, with covariance ranks of 1.02 to 1.15 out of 16. Retained frozen probes reached 19.64%–22.85% against 30.50% for alignment. The λ=0.01 run’s 20-NN probe reached 24.48% against 23.41% for alignment, alongside a numerically failed optimizer. Training took 2.91–2.98 H100-hours per weight, compared with 2.82 for SIGReg and 3.14 for EpiJEPA at λ=0.1. The combination of rank-one growth, weak frozen accuracy and numerical failures argues for deprioritizing the squared gradient-norm reward.

12 full-budget agreement runs have frozen probes alongside nonfinite optimizer state. Their per-seed accuracies remain in the failure table.
Across 6 seed-0 weights with a full schedule and finite optimizer state on cifar reference, the Spearman correlations of the final normalized score are backbone accuracy -0.54, raw trace +0.94, sample norm +0.03, covariance rank -0.77. These associations use the same validation sweep as selection.
For cifar reference, the selected weight 1 gives raw-head trace 14063.1745 ± 11054.7903 (2.78e+07 ± 2.16e+07× initialization), covariance rank 1.00 ± 1.71e-04 and participation ratio 1.00 ± 2.81e-05. The final normalized score is 580.083 ± 157.053 and mean sample norm is 15.48 ± 7.97. Frozen backbone accuracy is 33.59 ± 1.02% and 20-NN is 29.47 ± 1.06%. Training costs 0.38 ± 3.81e-03 GPU-hours at 3264.1 ± 32.8 images/s. The backbone validation differences are -34.51 points at 1.13× the training cost of Alignment, -44.06 points at 1.07× the training cost of EpiJEPA, -44.77 points at 1.11× the training cost of SIGReg.
For cifar raw, no eligible three-seed configuration. There is no selected full-budget comparison for this setting.
For imagenette raw, no eligible weight. There is no selected full-budget comparison for this setting.
Saved AdamW states contain nonfinite coordinates in 16 LocalEpi runs. The per-run table gives the observed epoch, number of affected moments and skipped optimizer steps. Full-schedule probe observations are retained when available.
The failure table records the last epoch, available measurements and cause for each affected run (n = 16).

### SliceEpi

The lower boundary extension, β=0.003, produced the strongest CIFAR reference-recipe candidate. Its head still had effective rank 1.0005 out of 64. With raw outputs, the selected CIFAR model averaged a head mean-vector norm of 534,000 and a mean pairwise distance of 98.4. Its final epoch-mean training score reached 1.94 × 10¹¹ times calibration while the head rank was 1.0001. Both its selected frozen and 20-NN probes were below the corresponding alignment controls.

On Imagenette the selected λ=0.01 model had a raw trace of 2.07 × 10⁶ and an effective rank of 1.35 out of 16. At λ=0.02 the final training score was 4.25 × 10¹³ times calibration. That checkpoint produced identical BF16 head outputs on all 2,048 fixed evaluation images. Their common vector had norm 3.87 million, with exactly zero trace, pairwise distance and effective rank. The selected model took 2.83 training H100-hours, close to alignment and SIGReg. The score rewarded large translations and one-direction variation in these runs. The observed probe and rank results support deprioritizing this projection-mixture reward in both recipes.

Across 6 seed-0 weights with a full schedule and finite optimizer state on cifar reference, the Spearman correlations of the final normalized score are backbone accuracy -0.89, raw trace -0.43, sample norm -0.60, covariance rank +0.77. These associations use the same validation sweep as selection.
For cifar reference, the selected weight 0.003 gives raw-head trace 4486.1473 ± 620.9848 (9.02e+06 ± 1.32e+06× initialization), covariance rank 1.00 ± 6.67e-05 and participation ratio 1.00 ± 1.35e-05. The final normalized score is 8.372 ± 0.955 and mean sample norm is 21.81 ± 5.28. Frozen backbone accuracy is 55.61 ± 0.97% and 20-NN is 43.33 ± 1.28%. Training costs 0.38 ± 2.47e-03 GPU-hours at 3249.3 ± 20.9 images/s. The backbone validation differences are -12.49 points at 1.14× the training cost of Alignment, -22.03 points at 1.08× the training cost of EpiJEPA, -22.75 points at 1.12× the training cost of SIGReg.
Across 5 seed-0 weights with a full schedule and finite optimizer state on cifar raw, the Spearman correlations of the final normalized score are backbone accuracy -0.90, raw trace +1.00, sample norm +0.00, covariance rank -0.70. These associations use the same validation sweep as selection.
For cifar raw, the selected weight 0.3 gives raw-head trace 16342.2672 ± 27689.0733 (3.39e+07 ± 5.75e+07× initialization), covariance rank 1.00 ± 5.62e-05 and participation ratio 1.00 ± 6.62e-06. The final normalized score is 1.94e+11 ± 1.43e+10 and mean sample norm is 534189.58 ± 17386.20. Frozen backbone accuracy is 38.53 ± 1.14% and 20-NN is 26.88 ± 0.90%. Training costs 0.38 ± 2.53e-03 GPU-hours at 3236.3 ± 21.3 images/s. The backbone validation differences are -1.14 points at 1.14× the training cost of Alignment, -37.97 points at 1.08× the training cost of EpiJEPA, -39.83 points at 1.12× the training cost of SIGReg.
Across 5 seed-0 weights with a full schedule and finite optimizer state on imagenette raw, the Spearman correlations of the final normalized score are backbone accuracy -0.70, raw trace +0.60, sample norm -0.90, covariance rank -0.10. These associations use the same validation sweep as selection.
For imagenette raw, the selected weight 0.01 gives raw-head trace 2.07e+06 (2.78e+08× initialization), covariance rank 1.35 and participation ratio 1.18. The final normalized score is 3.55e+13 and mean sample norm is 3.41e+06. Frozen backbone accuracy is 19.77% and 20-NN is 18.73%. Training costs 2.83 GPU-hours at 723.4 images/s. The backbone validation differences are -10.73 points at 1.00× the training cost of Alignment, -67.82 points at 0.90× the training cost of EpiJEPA, -70.11 points at 1.00× the training cost of SIGReg.
The failure table records the last epoch, available measurements and cause for each affected run (n = 1).

### CondEpi

CondEpi’s selected CIFAR reference recipe retained raw variance, with a mean trace of 162 and an effective rank of 1.001 out of 64. Its normalized reward reached 84.8. Both the frozen and 20-NN probes fell below alignment, EpiJEPA and SIGReg. The run took 0.405 training H100-hours on average, compared with 0.336 for alignment, 0.356 for EpiJEPA and 0.342 for SIGReg.

Calibration succeeded at every weight. All five raw-output CIFAR weights and all five Imagenette weights then diverged. The failures occurred by epoch 13 on CIFAR and epoch 15 on Imagenette. On the failing Imagenette batch at λ=0.01, mean held-out NLL went from 185 to 6.04 after one inner step, then to 1.17 × 10⁴, 9.42 × 10¹⁵ and infinity. The recorded reward was negative infinity. These failures prevent a full-budget raw-output comparison of variance, accuracy or cost. The four-update Imagenette profile used 43.85 GiB, compared with 43.71 GiB for alignment. Deprioritize the fixed four-step conditional formulation. [Failing updates and inner learning curves](evidence/nonfinite_steps.csv)

Across 5 seed-0 weights with a full schedule and finite optimizer state on cifar reference, the Spearman correlations of the final normalized score are backbone accuracy -0.20, raw trace -0.10, sample norm +0.40, covariance rank -0.30. These associations use the same validation sweep as selection.
For cifar reference, the selected weight 0.3 gives raw-head trace 162.1553 ± 73.6231 (323104.5287 ± 136353.0642× initialization), covariance rank 1.00 ± 3.52e-04 and participation ratio 1.00 ± 8.00e-05. The final normalized score is 84.782 ± 16.170 and mean sample norm is 31.26 ± 12.58. Frozen backbone accuracy is 32.77 ± 3.69% and 20-NN is 24.57 ± 1.36%. Training costs 0.40 ± 3.17e-03 GPU-hours at 3076.2 ± 24.1 images/s. The backbone validation differences are -35.33 points at 1.20× the training cost of Alignment, -44.88 points at 1.14× the training cost of EpiJEPA, -45.59 points at 1.18× the training cost of SIGReg.
For cifar raw, no eligible three-seed configuration. There is no selected full-budget comparison for this setting.
For imagenette raw, no eligible weight. There is no selected full-budget comparison for this setting.
The failure table records the last epoch, available measurements and cause for each affected run (n = 13).

## Search accounting, ablations and incomplete work

Resolved training trial counts by stage are 1 (9), 2 (38), 2-confirm (24), 2-extension (3), 3 (18), 4 (19), 4-only (3). The initial CIFAR candidate screen uses one seed per coefficient. The two best eligible configurations receive two further seeds. [Configuration groups](evidence/groups.csv) · [Validation selections and contingent slots](evidence/aggregate.json)

The ablation removes agreement and trains on −S/S₀. Each seed cell gives the full-budget frozen backbone accuracy when available. A dagger marks a retained probe from a run with nonfinite optimizer state. The group summaries use eligible full-budget runs. Early failures show the epoch in which the objective diverged.

| Dataset | Head | Score only | Seed 0 % | Seed 1 % | Seed 2 % | Eligible mean % | Raw trace / init | Raw covariance rank |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cifar | bn | CondEpi | 31.32 | 27.22 | 35.98 | 31.51 ± 4.38 | 504957.0189 ± 312194.2137 | 1.00 ± 3.34e-04 |
| cifar | bn | LocalEpi | 27.38 | 30.32 | 32.08 | 29.93 ± 2.37 | 4.08e+07 ± 4.30e+07 | 1.00 ± 1.03e-04 |
| cifar | bn | SliceEpi | 32.92 | 30.88 | 32.16 | 31.99 ± 1.03 | 792916.0267 ± 501424.3237 | 1.00 ± 1.96e-03 |
| cifar | raw | CondEpi | failed e1 | failed e1 | 39.94 | 39.94 | 957025.3958 | 1.91 |
| cifar | raw | LocalEpi | 30.64† | 32.90† | 36.50† | — | — | — |
| cifar | raw | SliceEpi | 18.58 | 13.36 | 37.72 | 23.22 ± 12.83 | 2.79e+14 ± 2.42e+14 | 1.00 ± 8.10e-06 |
| imagenette | raw | CondEpi | failed e1 | — | — | — | — | — |
| imagenette | raw | LocalEpi | 18.27† | — | — | — | — | — |
| imagenette | raw | SliceEpi | 17.22 | — | — | 17.22 | 5.49e+14 | 1.00 |

With output BatchNorm on CIFAR, the score-only frozen backbones reached 29.93 ± 2.37% for LocalEpi, 31.99 ± 1.03% for SliceEpi and 31.51 ± 4.38% for CondEpi. Their raw-head covariance ranks stayed near one. The published score-only EpiJEPA result was 44.21 ± 0.63%, with an unspecified CIFAR output-normalization flag. SliceEpi showed the largest observed dependence on agreement. Removing it reduced mean frozen validation accuracy from 55.61% to 31.99% with output BatchNorm and from 38.53% to 23.22% with raw outputs. All three raw LocalEpi ablations developed nonfinite AdamW state. Raw CondEpi diverged in the first epoch on seeds 0 and 1. Seed 2 finished with a head rank of 1.91 and 39.94% frozen accuracy.

On raw-output Imagenette, score-only SliceEpi reached 17.22% frozen accuracy and 15.97% on 20-NN. Its raw-head rank was 1.00001 and its trace reached 5.49 × 10¹⁴ times initialization. The published raw-output score-only EpiJEPA ablation reached 37.35% frozen and 30.06% on 20-NN. Score-only LocalEpi returned an 18.27% frozen probe with 54,711 infinite AdamW second moments, and score-only CondEpi diverged in epoch 1. Removing agreement also changes the weighting of the remaining objective, which limits causal interpretation of the accuracy differences.


| Run | Status | Last complete epoch | Frozen validation % | Raw covariance rank | Reason |
|---|---|---:|---:|---:|---|
| cifar-raw-align-w0-s2 | collapsed | 100 | 39.88 | 56.97 | Raw-head trace below the declared threshold |
| cifar-raw-local-w0.03-s0 | diverged | 100 | 30.86 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 2425}. Frozen probes retained. |
| cifar-raw-local-w0.1-s0 | diverged | 100 | 28.58 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 22809}. Frozen probes retained. |
| cifar-raw-local-w0.3-s0 | diverged | 100 | 27.48 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 29386}. Frozen probes retained. |
| cifar-raw-cond-w0.01-s0 | diverged | 2 | — | — | nonfinite objective in epoch 3, step 7 |
| cifar-raw-cond-w0.03-s0 | diverged | 0 | — | — | nonfinite objective in epoch 1, step 144 |
| cifar-raw-cond-w0.1-s0 | diverged | 12 | — | — | nonfinite objective in epoch 13, step 49 |
| cifar-raw-cond-w0.3-s0 | diverged | 0 | — | — | nonfinite objective in epoch 1, step 82 |
| cifar-raw-cond-w1-s0 | diverged | 0 | — | — | nonfinite objective in epoch 1, step 31 |
| cifar-raw-local-w3-s0 | diverged | 100 | 32.16 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 29933}. Frozen probes retained. |
| cifar-raw-local-w1-s1 | diverged | 100 | 30.64 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 44310}. Frozen probes retained. |
| cifar-raw-local-w1-s2 | diverged | 100 | 34.48 | 1.01 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 696955}. Frozen probes retained. |
| cifar-raw-local-w0.01-s2 | diverged | 100 | 24.94 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 595}. Frozen probes retained. |
| cifar-raw-local-w1-s0-only | diverged | 100 | 30.64 | 1.04 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 20370}. Frozen probes retained. |
| cifar-raw-local-w1-s1-only | diverged | 100 | 32.90 | 1.00 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 31039}. Frozen probes retained. |
| cifar-raw-local-w1-s2-only | diverged | 100 | 36.50 | 1.01 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 3201}. Frozen probes retained. |
| cifar-raw-cond-w1-s0-only | diverged | 0 | — | — | nonfinite objective in epoch 1, step 18 |
| cifar-raw-cond-w1-s1-only | diverged | 0 | — | — | nonfinite objective in epoch 1, step 22 |
| imagenette-raw-align-w0-s0 | collapsed | 800 | 30.50 | 1.01 | Raw-head trace below the declared threshold |
| imagenette-raw-local-w0.01-s0 | diverged | 800 | 22.85 | 1.03 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 635591}. Frozen probes retained. |
| imagenette-raw-local-w0.02-s0 | diverged | 800 | 21.45 | 1.11 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 196519}. Frozen probes retained. |
| imagenette-raw-local-w0.05-s0 | diverged | 800 | 20.82 | 1.15 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 838859}. Frozen probes retained. |
| imagenette-raw-local-w0.1-s0 | diverged | 800 | 21.53 | 1.12 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 244576}. Frozen probes retained. |
| imagenette-raw-local-w0.2-s0 | diverged | 800 | 19.64 | 1.02 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 37979}. Frozen probes retained. |
| imagenette-raw-local-w1-s0-only | diverged | 800 | 18.27 | 1.04 | Nonfinite AdamW state at full schedule: {'exp_avg': 0, 'exp_avg_sq': 54711}. Frozen probes retained. |
| imagenette-raw-slice-w0.02-s0 | collapsed | 800 | 18.11 | 0.00 | Raw-head trace below the declared threshold |
| imagenette-raw-cond-w0.01-s0 | diverged | 14 | — | — | nonfinite objective in epoch 15, step 7 |
| imagenette-raw-cond-w0.02-s0 | diverged | 10 | — | — | nonfinite objective in epoch 11, step 10 |
| imagenette-raw-cond-w0.05-s0 | diverged | 1 | — | — | nonfinite objective in epoch 2, step 4 |
| imagenette-raw-cond-w0.1-s0 | diverged | 0 | — | — | nonfinite objective in epoch 1, step 27 |
| imagenette-raw-cond-w0.2-s0 | diverged | 0 | — | — | nonfinite objective in epoch 1, step 25 |
| imagenette-raw-cond-w1-s0-only | diverged | 0 | — | — | nonfinite objective in epoch 1, step 22 |

## Implementation checks and cost

FP64 directional derivatives cover each candidate and both halves of the held-out rollout. On CIFAR, a deterministic small-batch check reproduced calibration, one AdamW update and BatchNorm state for all three reference controls. A CPU continuation check reproduced the model, optimizer, calibration and RNG states exactly. [Candidate checks](evidence/candidate-validation.txt) · [Reference and resume checks](evidence/protocol-validation.txt)

The scheduler records 87.16 allocated GPU-hours across 59 single-H100 jobs on snow.research.er as of 2026-11-30T21:09:11.679346+00:00. This includes profiling, replay and verification. The cost table breaks down timed phases within benchmark runs. [EAI job accounting](evidence/eai_jobs.csv)

On a real Imagenette CUDA continuation, the next image tensor, batch IDs, learning rates and scaler matched. The maximum next-loss difference was 0. The largest parameter or buffer difference after the update was 2.72e-06. [GPU replay evidence](evidence/imagenette-resume.json)

17 four-update real-data profiles have measurements at the prescribed input shapes. Their timings include startup and the first-step gradient diagnostic. [Pilot measurements](evidence/pilot_profiles.csv) · [Measured benchmark phase costs](evidence/cost.csv)

In the fixed synthetic check all three methods assigned a positive score to a constant input. This establishes a failure mode of the score and leaves trained-representation behavior to the benchmark measurements. [Scores and perturbation responses](evidence/synthetic.json)

The sweep, trajectory and spectrum plots use seed 0. The selected-accuracy plot shows sample SD for multiple observations and labels methods with no eligible run. Where a candidate has no selected weight, trajectory panels show β=0.1 or λ=0.05. Spectrum legends give the last measured epoch.

2 early failures lacked an original epoch checkpoint. Independent replays started from the original seeds and configurations and saved their own diagnostic checkpoints. 2 reproduced divergence in the original failure epoch and 0 at the original update. The replay inventory links the separately stored evidence. [Replay inventory](evidence/failure_replays.csv)

The first Imagenette profiling job recorded 6 startup failures because its container lacked the Git executable. Reading the mounted checkout revision directly allowed the rerun to proceed. [Attempt log inventory](evidence/attempts.csv)

- [Pilot throughput](evidence/figures/pilot_throughput.png)
- [Validation accuracy](evidence/figures/validation_accuracy.png)
- [Selected accuracy](evidence/figures/selected_accuracy.png)
- [Variance rank](evidence/figures/variance_rank.png)
- [Scale behavior](evidence/figures/scale_behavior.png)
- [Covariance spectra](evidence/figures/covariance_spectra.png)
- [Training cost](evidence/figures/training_cost.png)

[Launch, resume, evaluation and regeneration commands](METHOD.md) · [Collapse-threshold sensitivity](evidence/collapse_sensitivity.csv) · [Raw-feature trajectories](evidence/trajectories.csv) · [Losses, auxiliary learning curves and scale saturation](evidence/objectives.csv) · [Failing updates and held-out NLL curves](evidence/nonfinite_steps.csv) · [Reference audit](REFERENCE_AUDIT.md)
