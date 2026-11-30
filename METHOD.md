# EpiJEPA regularizer study

All runs use the pinned architectures, augmentations, optimizer parameter groups and probes described in [the reference audit](REFERENCE_AUDIT.md). The two CIFAR comparisons differ at the output of the 64-dimensional projection head. The reference EpiJEPA, alignment and candidate recipes include non-affine BatchNorm. The standalone comparison applies the loss to raw outputs. CIFAR SIGReg is shared across comparisons. Imagenette's 16-dimensional output is already raw, so a single run supplies both comparisons. Internal backbone and projector normalization remain part of the architecture.

## Scores

The auxiliary learners use natural-log negative likelihood per example and predicted coordinate. Their parameters are initialized anew at every outer update. Each view uses the same initial parameters, directions, coordinate partition and image split. Views have independent gradients and inner updates. The scalar reward is the arithmetic mean of their scores. Labels never enter any score.

**LocalEpi** maps observed embeddings to a standard-normal base using four affine RealNVP couplings. The first conditioner sees even coordinates and transforms odd coordinates. Their roles swap after every layer. Each conditioner is an MLP with two 64-wide SiLU hidden layers, with shift and raw log scale outputs. The transformed coordinates equal `(b - shift) * exp(-s)` with `s = 2*tanh(raw/2)`. The NLL in the observed coordinates adds the sum of these log scales to the base NLL. We differentiate the mean NLL with respect to every weight and bias, sum their squared gradients, then differentiate that scalar into the encoder. Each view receives its own differentiation before averaging. One flow initialization per outer step gives 41,728 auxiliary parameters on CIFAR and 23,104 on Imagenette.

**SliceEpi** draws 64 independent vectors of independent standard normals, normalizing each vector to unit Euclidean length. Each scalar projection gets an independent eight-component Gaussian mixture. Its 24 parameters are eight logits, means and raw scales. The initial logits are zero, the means are independent standard-normal draws, and the scales are one. The scale is `0.001 + softplus(raw)` with `raw = log(expm1(1 - 0.001))` initially. Mixture NLL uses log-softmax and log-sum-exp. The 64 tasks have 1,536 parameters in total.

**CondEpi** draws four independent uniform coordinate permutations and divides each into equal halves. Each half predicts the other through a separate two-hidden-layer, width-64 SiLU network. The output is a diagonal Gaussian mean and raw log-scale prediction. We use `log_sd = -1 + 6*tanh(raw/6 + atanh(1/6))`, which maps zero to zero and has bounds −7 and 5. The per-task NLL divides by the predicted dimension. All eight networks and both conditioning and target embeddings contribute gradients. Across eight learners, the parameter counts are 83,456 on CIFAR and 46,208 on Imagenette.

For both MLP-based methods, the hidden weights and biases are independently uniform on ±1/√fan-in. Final weights are drawn in the same way and multiplied by 0.1. The final biases are zero, so the initialized networks have small, input-dependent outputs. The learners have no activation normalization or persistent optimizer state.

For SliceEpi and CondEpi, we sort unique image IDs, randomly permute them, and assign equal halves to fitting and scoring. All views share these assignments. Four out-of-place functional SGD updates use the entire fitting half and initial learning rate 0.01. Batched learners differentiate the **sum** of the separate per-task, per-view fitting losses. The outer score is the mean held-out loss across checkpoints 0 through 3 minus the held-out loss at checkpoint 4, averaged over learners and views. All five checkpoints use the same scoring half. Neither initialization nor fitting data depend on scoring labels. Shared encoder BatchNorm couples examples within an outer batch. Negative scores enter the objective unchanged.

## Calibration, randomness and objectives

Four dedicated device generators use run seed offsets 71000 for initialization, 73000 for directions, 79000 for partitions and 83000 for image assignments. Their states are checkpointed. CIFAR keeps its separate upstream generators for example order and augmentation. Epoch-boundary checkpoints also save the outer model and optimizer, online head, scheduler, scaler, process RNGs and, on Imagenette, augmentation worker states. A resumed persistent loader restores each worker's Torch, NumPy and Python RNGs and avoids consuming an extra main-process base-seed draw. Calibration cache and RNG state are restored before subsequent training.

CIFAR minimizes alignment divided by A0 plus the weighted regularization term. Its unscaled alignment is mean squared view difference divided by four. The regularization term is −S/S0 for scores and positive SIGReg/SIGReg0 for the penalty. Imagenette uses view-mean squared deviation, weighting agreement by 1−λ and regularization by λ. Its original SIGReg uses the unscaled positive penalty. Score-only arms minimize −S/S0 and retain the detached Imagenette online probe. This changes the objective's overall scale. The three auxiliary score calculations run in FP32 outside autocast during both calibration and training. Tiny derivative checks run in FP64.

A denominator must be finite and exceed 1e−8. For SliceEpi or CondEpi only, an invalid denominator triggers retries at 0.003 and then 0.03 using the same detached calibration embeddings, initial RNG states and image assignments. Four new encoder passes are unnecessary. Every attempted score, sample SD, denominator and normalized score is retained, including invalid values. Auxiliary scales have diagnostic saturation bands of 1% above the mixture floor and 0.01 log units from the flow/conditional bounds. A nonfinite objective or monitored parameter gradient is logged as divergence.

## Optimizer-state measurements

Before any full-schedule candidate probe became available, an Imagenette LocalEpi checkpoint showed a finite loss alongside infinite AdamW second moments. Final checkpoint inspection records nonfinite first and second moments, the Adam step counters and the attempted update count. A completed schedule with nonfinite optimizer state is recorded as a numerical failure, with its frozen probes and exposure retained. The intermediate observer samples checkpoints when the magnitude of the epoch-mean normalized score reaches 10⁸. Its recorded epoch gives an upper bound on the onset of nonfinite state. After the network filesystem invalidated a live mapping during checkpoint replacement, the observer began reading a private copy. Terminal optimizer checks use the completed checkpoint. [Checkpoint measurements](../artifacts/optimizer-monitor.log)

A logging revision uses FP64 accumulation for the detached parameter-gradient norm because finite gradients above the FP32 squaring range can produce an infinite diagnostic. The differentiation and training arithmetic are the same in both revisions. In-flight processes retain their original instrumentation. Each run records its code hash and an epoch-boundary continuation across these specific revisions records both hashes. The membership of the global validation lock is rechecked immediately before loading any official test examples.

## Selection and measurement

The initial CIFAR screen has 30 candidate configurations and five standalone EpiJEPA configurations at seed 0. A boundary winner can add one seed-0 trial per group at 0.003 or 3. The best two eligible weights in each of seven groups proceed to seeds 1 and 2, for up to 28 additional trials. Eligibility requires a finite, full-schedule result above the predeclared raw-head variance threshold. Selection uses mean validation backbone accuracy across all three seeds. Ties favor the smaller coefficient. If no weight is eligible, the three-seed comparison is reported as failed. The default auxiliary configuration still receives its score-only ablation. Twelve full-schedule CIFAR controls include a shared raw SIGReg and a separate raw alignment control. The 18 candidate score-only runs have the same update budget. All official-test probes depend on a single persisted global selection lock.

Imagenette has four fixed controls and 15 candidate seed-0 trials. Selection uses frozen validation backbone accuracy. Each candidate also gets a score-only run. Once every coefficient for one candidate has resolved the same valid auxiliary settings and S0, its score-only arm is uniquely determined and can run concurrently. The selection code reads only frozen probes from runs trained with agreement. A candidate within one percentage point of the better regularized baseline on frozen validation is eligible for seeds 1 and 2, together with the strongest seed-0 EpiJEPA weight and SIGReg. Accuracy is reported separately for the final online head, best online epoch, frozen probe and 20-nearest-neighbor probe. All Imagenette scores use the validation set.

At initialization, epoch 1, every 10 CIFAR or 80 Imagenette epochs, and the final epoch, we evaluate 2,048 fixed unaugmented validation images. CIFAR uses the first 2,048 in the pinned permutation. Imagenette uses a seed-746 permutation of its sorted validation dataset. All runs store the IDs. Diagnostics are measured with the encoder in evaluation mode. Covariance uses float64 centered features and the sample denominator N−1. With covariance eigenvalues normalized to probabilities p, we compute effective rank exp(−Σp log p) and participation ratio 1/Σp². At exactly zero trace, both equal zero. A raw-head trace below 10⁻⁴ times its initial trace flags collapse; sensitivities at 10⁻⁵ and 10⁻³ are recorded. Continuous ranks, the full spectrum, relative and absolute numerical ranks, coordinate SDs, feature norm, mean-vector norm and mean distance between fixed disjoint random pairs accompany the flag.

Every epoch records the raw and normalized objective terms, per-view scores, the mean fit and held-out curves when applicable, and density-scale diagnostics. At monitored epochs the first update also records the separate L2 norms of the weighted agreement and regularization gradients over encoder/projector parameters before the update. CIFAR additionally reports 20-nearest-neighbor validation accuracy using the same feature preprocessing as ridge. Imagenette uses the pinned frozen probe and 20-nearest-neighbor calculation. Timing breaks out calibration, training, fixed diagnostics, online validation, frozen probe and checkpoint I/O, with memory peaks and per-phase GPU-hours. Online-head training is part of its shared training forward/backward pass. Four-update pilots are identified separately from benchmark runs.

## Commands

Run from the isolated checkout at `/home/toolkit/epijepa/study`. The project-local Python environment lives at `../.venv`. The EAI launcher checks the requested account against the account lookup and records its dry run, exact argument vector, job ID and submitted resources. Each worker requests one H100, 16 CPUs and 128 GB. Research artifacts and attempt logs live under `../artifacts`. The untouched upstream reference tables remain under `results/`.

```bash
# Environment from the committed version lock
uv venv --python 3.11 ../.venv
uv pip install --python ../.venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match -r configs/environment.lock

# Data preparation (verifies both archive checksums)
bash experiments/prepare_data.sh

# Analytical checks and fixed failure-mode measurements
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../.venv/bin/python -m pytest -q tests
../.venv/bin/python -m experiments.synthetic

# Profile each dataset on an approved one-GPU job
python3 -m experiments.submit --account snow.research.er profile cifar
python3 -m experiments.submit --account snow.research.er profile imagenette
python3 -m experiments.submit --account snow.research.er verify imagenette

# Maintain the study worker pools, perform staged selection, and resume on interruption
../.venv/bin/python -u -m experiments.supervise --account snow.research.er --cifar-workers 16 --imagenette-workers 12

# Alternatively launch batches of independent workers directly
python3 -m experiments.submit --account snow.research.er worker cifar --count 8
python3 -m experiments.submit --account snow.research.er worker imagenette --count 8
../.venv/bin/python -m experiments.queue manifest

# Inside an allocated GPU job, run/resume one resolved arm
../.venv/bin/python -m experiments.run --dataset cifar --method slice --norm raw --weight 0.1 --seed 0
# Frozen official evaluation example for a fixed control, after the global lock
../.venv/bin/python -m experiments.run --dataset cifar --method epi --norm bn --weight 0.3 --seed 0 --official

# Refresh EAI allocation durations when connected to the scheduler
../.venv/bin/python -m experiments.accounting

# Regenerate measured tables, result figures and report from saved artifacts
OPENBLAS_NUM_THREADS=2 ../.venv/bin/python -m experiments.report
../.venv/bin/python -m experiments.audit_results
../.venv/bin/python -m experiments.revisions
../.venv/bin/python -m experiments.verify_completion
```

Scientific failures write the raw objective diagnostics. The terminal-state instrumentation also snapshots the encoder, optimizer, auxiliary and process RNGs after a failing forward. For early failures predating that instrumentation, a separate diagnostic replay can reconstruct a checkpoint under the same seed and configuration, capped at the originally failed epoch. Each replay records whether the failure step matched.

```bash
python3 -m experiments.submit --account snow.research.er replay imagenette
```

The launcher resumes full runs at the last atomic epoch checkpoint. Interrupted partial epochs are repeated with restored randomness. Training and official evaluation each write a separate log per process attempt. The four-update profiling directory cannot satisfy a full-run task.

The completion check reconstructs the required grid, boundary extensions, shortlists, winners and official-test eligibility from the individual validation records. It verifies the timing of the first official attempt against the last selection-training result, reads the saved training and RNG state, and checks source dimensions, spectra, exposure and profile coverage. The per-run data include the last observed online epoch for early Imagenette failures and separate terminal frozen probes when an optimizer failed at full budget.

The report recomputes the numeric tables and figures from the saved artifacts. Its final interpretation is tied to the SHA-256 digest of the terminal measurements in `evidence/aggregate.json` so an independent replication can supply its own interpretation.
