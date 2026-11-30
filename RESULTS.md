# EpiJEPA study results

Snapshot at 2026-11-30 17:09 UTC. The resolved benchmark training manifest contains 38 pending, 28 running. An additional 18 groups depend on earlier measurements. The run table includes every resolved configuration, seed, epoch count, failure reason and artifact path. [Per-run observations](evidence/runs.csv) · [Manifest](../artifacts/manifest.json)

## External reference results

| Measurement | Alignment | EpiJEPA | SIGReg |
|---|---:|---:|---:|
| CIFAR validation backbone, three seeds | 68.19 ± 0.43 | 77.55 ± 0.61 | 78.41 ± 0.22 |
| CIFAR official test backbone, three seeds | 68.50 ± 0.35 | 76.64 ± 0.36 | 77.53 ± 0.34 |
| Imagenette frozen validation backbone | 23.31 at 231 epochs | 87.16 at λ=0.1 and 87.67 at λ=0.2 | 90.22 at λ=0.02 |

These are published percentages. The reference CIFAR embedding covariance ranks are 58.4 for post-BN EpiJEPA and 24.7 for raw SIGReg. The original score-only EpiJEPA validation backbone reached 44.21 ± 0.63% on CIFAR with output BN and 37.35% on Imagenette. [Pinned reference results](https://github.com/the-puzzler/epijepa/blob/0d43616d8c362c97cbf431e6a1cc69a87545d17b/README.md)

## Reproduction of fixed controls

Alignment has 0/3 full-schedule CIFAR probe results.
EpiJEPA has 0/3 full-schedule CIFAR probe results.
SIGReg has 0/3 full-schedule CIFAR probe results.

## Reference recipes on CIFAR-10

Alignment, EpiJEPA and the three candidates use non-affine output BatchNorm. SIGReg uses raw outputs. Accuracies refer to the backbone. Multiple seeds are summarized with the sample SD.

Frozen validation measurements for the fixed controls and selected configurations are pending.

## Standalone comparison on CIFAR-10

The loss receives raw head outputs in every arm. Backbone normalization is retained.

Frozen validation measurements for the fixed controls and selected configurations are pending.

## Imagenette transfer

Both comparisons share the raw projector. The selected result is exploratory and validation-selected.

Frozen validation measurements for the fixed controls and selected configurations are pending.

## Official CIFAR test

The global lock permits evaluations only after all potentially dependent CIFAR selections resolve.

No new official-test measurement is available.

## Candidate outcomes

### LocalEpi

No full-schedule frozen probe for LocalEpi is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.
Saved AdamW states contain nonfinite coordinates in 5 LocalEpi runs. The per-run table gives the observed epoch, number of affected moments and skipped optimizer steps. Full-schedule probe observations are retained when available.

### SliceEpi

No full-schedule frozen probe for SliceEpi is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.

### CondEpi

No full-schedule frozen probe for CondEpi is available. The matched experiments have yet to establish variance retention, dimensional diversity, semantic accuracy or relative training cost.

## Search accounting, ablations and incomplete work

Resolved training trial counts by stage are 1 (9), 2 (38), 4 (19). The initial CIFAR candidate screen uses one seed per coefficient. The two best eligible configurations receive two further seeds. [Configuration groups](evidence/groups.csv) · [Validation selections and contingent slots](evidence/aggregate.json)

## Implementation checks and cost

FP64 directional derivatives cover each candidate and both halves of the held-out rollout. On CIFAR, a deterministic small-batch check reproduced calibration, one AdamW update and BatchNorm state for all three reference controls. A CPU continuation check reproduced the model, optimizer, calibration and RNG states exactly. [Candidate checks](evidence/candidate-validation.txt) · [Reference and resume checks](evidence/protocol-validation.txt)

On a real Imagenette CUDA continuation, the next image tensor, batch IDs, learning rates and scaler matched. The maximum next-loss difference was 0. The largest parameter or buffer difference after the update was 2.72e-06. [GPU replay evidence](evidence/imagenette-resume.json)

17 four-update real-data profiles have measurements at the prescribed input shapes. Their timings include startup and the first-step gradient diagnostic. [Pilot measurements](evidence/pilot_profiles.csv) · [Measured benchmark phase costs](evidence/cost.csv)

In the fixed synthetic check all three methods assigned a positive score to a constant input. This establishes a failure mode of the score and leaves trained-representation behavior to the benchmark measurements. [Scores and perturbation responses](evidence/synthetic.json)

The plots use seed 0. Where selection is pending, trajectory panels show β=0.1 or λ=0.05 for candidates. Spectrum legends give the last measured epoch. The cost and trajectory panels can include ongoing runs.

The first Imagenette profiling job recorded 6 startup failures because its container lacked the Git executable. Reading the mounted checkout revision directly allowed the rerun to proceed. [Attempt log inventory](evidence/attempts.csv)

- [Pilot throughput](evidence/figures/pilot_throughput.png)
- [Variance rank](evidence/figures/variance_rank.png)
- [Scale behavior](evidence/figures/scale_behavior.png)
- [Covariance spectra](evidence/figures/covariance_spectra.png)
- [Training cost](evidence/figures/training_cost.png)

[Launch, resume, evaluation and regeneration commands](METHOD.md) · [Raw-feature trajectories](evidence/trajectories.csv) · [Reference audit](REFERENCE_AUDIT.md)
