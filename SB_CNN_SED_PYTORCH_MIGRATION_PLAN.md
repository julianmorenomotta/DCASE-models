# SB_CNN_SED PyTorch Reproduction Plan (New Repository)

## Scope Clarification

This plan assumes you are building a completely new repository. It does not depend on keeping, extending, or refactoring the original repository codebase.

The original repository is used only as a reference specification for:
- model architecture
- data/feature behavior
- training/evaluation protocol
- expected artifacts and metrics


## Target Reproduction Contract

The reproduction target is defined by the paper notebook and saved artifacts, not by whichever defaults currently exist in the codebase.

Primary references:
- notebooks/papers/SB_CNN_SED/paper_SalamonBello_IEEE-WASPAA-2017_CNN_SED.ipynb
- trained_models/SB_CNN_SED/URBAN_SED/model.json
- notebooks/papers/SB_CNN_SED/training.log
- parameters.json

The migrated implementation must preserve:
- Input representation and sequence shape used in the paper workflow.
- Model architecture and output semantics.
- Training/evaluation protocol and fold handling.
- Artifact structure and experiment traceability.

## Baseline Architecture to Reproduce

From the paper artifact model configuration, reproduce this network exactly:

- Input: mel sequence shaped 32 x 64 (time x frequency).
- Add channel dimension: 1 channel.
- Conv block 1:
  - Conv2D(filters=64, kernel=5x5, padding=valid, activation=relu)
  - MaxPool2D(pool=2x2)
  - BatchNorm
- Conv block 2:
  - Conv2D(filters=64, kernel=5x5, padding=valid, activation=relu)
  - MaxPool2D(pool=2x2)
  - BatchNorm
- Conv block 3:
  - Conv2D(filters=64, kernel=5x5, padding=valid, activation=relu)
  - BatchNorm
- Classifier head:
  - Flatten
  - Dropout(0.5)
  - Dense(64, relu)
  - Dropout(0.5)
  - Dense(num_classes, sigmoid)

Implementation note:
- Ensure identical tensor layout decisions in PyTorch (N, C, H, W) and convert input accordingly.

## Data and Feature Pipeline Contract

Reproduce feature extraction behavior from current repository logic.

Expected configuration (from parameters and notebook):
- Feature type: MelSpectrogram
- Sample rate: 22050 Hz
- FFT size: 1024
- Analysis window: 1024
- Hop length: 680
- Mel bands: 64
- sequence_time: 1.0 s
- sequence_hop_time: 0.5 s
- Expected sequence shape in artifact: 32 x 64

Pipeline elements to preserve:
- Audio loading behavior (mono handling, resampling).
- Signal padding behavior.
- STFT and power conversion.
- Mel filterbank projection and power-to-dB scaling.
- Sequence framing/slicing behavior.
- Train-only scaler fitting and transform of val/test with same scaler.

Source references:
- dcase_models/data/feature_extractor.py
- dcase_models/data/features.py
- dcase_models/data/scaler.py
- dcase_models/data/data_generator.py

## Dataset and Split Contract

Target dataset for paper reproduction:
- URBAN-SED_v2.0.0

Split/evaluation protocol:
- Follow train/validate/test setup used by evaluation_mode and notebook execution.
- Preserve fold logic from utility functions and dataset classes.

Source references:
- parameters.json
- dcase_models/util/data.py
- scripts/train_model.py
- scripts/evaluate_model.py

## Training Contract

Implement a PyTorch training loop that mirrors behavior of the current workflow:

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 128
- Epochs: 300 for paper-style run (notebook override)
- Early stopping patience: 100 for paper-style run
- Output activation/loss pairing: sigmoid + appropriate binary multi-label criterion
- Best-checkpoint saving and training log persistence

Required run outputs:
- Best model checkpoint
- Per-epoch training log (loss, ER/F1 if available during training)
- Saved scaler
- Run manifest (all hyperparameters + environment)

## Implementation Phases (New Repo)

### Phase 0: Freeze Baseline and Scope

Deliverables:
- A frozen baseline manifest with exact references to notebook, parameters, and model JSON.
- A signed-off acceptance criteria document (this file).

Tasks:
1. Confirm canonical target artifacts.
2. Confirm class count and dataset version used in reproduction run.
3. Decide strictness level for parity (shape-level, metric-level, or both).

### Phase 1: PyTorch Data Pipeline Parity

Deliverables:
- PyTorch-compatible feature extraction module with test coverage.
- Data loader that reproduces fold semantics and scaler behavior.

Tasks:
1. Port MelSpectrogram extraction and framing logic.
2. Port scaler logic and train/val/test usage constraints.
3. Validate output shape and summary statistics against baseline pipeline.
4. Add reproducibility checks on a fixed subset of files.

Acceptance checks:
- Feature shape parity for sampled files.
- Similar per-feature statistics after scaling.

### Phase 2: PyTorch Model Parity

Deliverables:
- SB_CNN_SED PyTorch module.
- Model summary script that reports parameter counts and layer outputs.

Tasks:
1. Implement architecture exactly as specified.
2. Add unit tests for forward pass and output shape.
3. Verify parameter count and intermediate shape compatibility.

Acceptance checks:
- Output shape matches expected (batch, num_classes).
- Parameter count and layer order consistent with reference model intent.

### Phase 3: Training and Evaluation Port

Deliverables:
- PyTorch training script.
- PyTorch evaluation script.
- Artifact and log writer.

Tasks:
1. Port early stopping and checkpointing behavior.
2. Port metrics reporting for SED run.
3. Recreate experiment directory structure.
4. Run one full reproduction experiment.

Acceptance checks:
- End-to-end run completes without manual intervention.
- Artifacts are produced in expected structure.
- Metrics are comparable to baseline range.

### Phase 4: Parity Validation and Report

Deliverables:
- Parity report documenting architecture, feature, and metric comparisons.

Tasks:
1. Compare feature parity outputs.
2. Compare training curves and final metrics against notebook/log.
3. Document discrepancies and root-cause hypotheses.

Acceptance checks:
- Reproduction report concludes parity level and remaining gaps.

### Phase 5: Hardening and Release

Deliverables:
- Stable training and evaluation CLI in the new repository.
- CI checks for linting, tests, and smoke training.
- Versioned first release with reproducibility report.

Tasks:
1. Finalize repo documentation and quickstart execution flow.
2. Add CI workflow for tests and basic training smoke run.
3. Tag release with locked environment files and parity report.

Acceptance checks:
- Fresh clone can run train/eval from docs without manual fixes.
- CI/test suite passes on the new-repo codebase.

## Required New Repository Scaffold (Implementation Checklist)

Create the new repository with this structure:

```text
sb-cnn-sed-pytorch/
  README.md
  pyproject.toml
  requirements.txt
  requirements-dev.txt
  .gitignore
  .editorconfig
  configs/
    base.yaml
    urban_sed_repro.yaml
  data/
    raw/
    processed/
    manifests/
  src/
    sbcnn_sed/
      __init__.py
      config.py
      utils/
        seeds.py
        io.py
        logging.py
        manifest.py
      data/
        audio.py
        features.py
        scaler.py
        splits.py
        dataset.py
        dataloader.py
      model/
        sb_cnn_sed.py
      train/
        engine.py
        callbacks.py
        checkpoint.py
      eval/
        metrics.py
        inference.py
      cli/
        train.py
        evaluate.py
        extract_features.py
        download_dataset.py
  scripts/
    run_train.sh
    run_eval.sh
  tests/
    test_features.py
    test_scaler.py
    test_model_shapes.py
    test_training_smoke.py
  reports/
    parity/
```

1. Implement core model module in the new repo:
- src/sbcnn_sed/model/sb_cnn_sed.py
- Include exact architecture and shape checks against the reference contract.

2. Implement training and evaluation engines:
- src/sbcnn_sed/train/engine.py
- src/sbcnn_sed/eval/inference.py
- src/sbcnn_sed/eval/metrics.py

3. Implement full data pipeline:
- src/sbcnn_sed/data/audio.py
- src/sbcnn_sed/data/features.py
- src/sbcnn_sed/data/scaler.py
- src/sbcnn_sed/data/splits.py
- src/sbcnn_sed/data/dataset.py
- src/sbcnn_sed/data/dataloader.py

4. Implement clean CLI entry points (no backend selector needed):
- src/sbcnn_sed/cli/train.py
- src/sbcnn_sed/cli/evaluate.py
- src/sbcnn_sed/cli/extract_features.py
- src/sbcnn_sed/cli/download_dataset.py

5. Add reproducibility utilities:
- src/sbcnn_sed/utils/seeds.py for python, numpy, torch, dataloader worker seeds
- src/sbcnn_sed/utils/manifest.py for environment and run metadata capture

6. Add tests in the new repository:
- tests/test_features.py
- tests/test_scaler.py
- tests/test_model_shapes.py
- tests/test_training_smoke.py

7. Add documentation in the new repository:
- README.md with end-to-end quickstart
- docs/reproduction_protocol.md with full experiment contract
- docs/parity_report_template.md for architecture/data/metric parity reporting

## Script Creation Plan (New Repo)

Create scripts in this order so dependencies are satisfied:

1. scripts/download_dataset.py
- Download or validate URBAN-SED dataset presence.
- Write dataset manifest file with path and checksum summary.

2. scripts/extract_features.py
- Read YAML config.
- Run MelSpectrogram extraction and write feature files.
- Emit feature manifest (shape stats, count, config snapshot).

3. scripts/train.py
- Build loaders, fit/apply scaler, initialize model, run training loop.
- Save best checkpoint, training log, config snapshot, run manifest.

4. scripts/evaluate.py
- Load checkpoint + scaler + test split.
- Run inference and compute SED metrics.
- Write eval.json and optional per-class summary.

5. scripts/report_parity.py
- Compare architecture, feature stats, and final metrics against target references.
- Produce markdown report under reports/parity/.

Each script must support:
- --config path/to/config.yaml
- --output_dir path/to/run_or_report_dir
- --seed integer
- --device cpu|cuda

## New Repo Initialization Plan

1. Initialize repository and packaging:
- git init
- create pyproject.toml with console scripts for CLI entry points
- add requirements and dev requirements

2. Set code quality baseline:
- ruff/black/isort/mypy configuration
- pre-commit hooks

3. Add CI pipeline:
- lint + unit tests + training smoke test
- artifact upload for logs from smoke run

4. Add reproducible environment options:
- requirements lock file
- optional Dockerfile with CUDA and CPU variants

## Experiment Tracking Specification

Every experiment must write:
- config.json: full resolved run configuration
- env.json: python version, torch version, cuda info, platform
- manifest.json: git branch, commit hash, timestamp, dataset hash/version
- training.log: epoch-wise metrics
- best.ckpt: best model weights
- scaler.pickle (or torch-equivalent serialized scaler)
- eval.json: final metrics and per-class breakdown

## Reproducibility Controls

Mandatory controls:
- Set deterministic seeds for python, numpy, torch.
- Record seed values in manifest.
- Record dependency versions.
- Pin key package versions in environment file.

Recommended controls:
- Use deterministic cuDNN mode when acceptable for speed.
- Avoid hidden data-order nondeterminism by controlling DataLoader workers and shuffling seed.

## Risks and Mitigations

1. Risk: Numeric drift between frameworks.
- Mitigation: Validate feature parity before model training, then architecture parity, then metrics.

2. Risk: Dataset/environment mismatch.
- Mitigation: Capture dataset path/version hash and environment manifest in all runs.

3. Risk: Ambiguity between notebook-specific settings and defaults.
- Mitigation: Treat notebook paper run parameters as authoritative for reproduction target.

4. Risk: Silent behavior differences in padding/framing.
- Mitigation: Add file-level regression tests for exact feature tensor shapes and selected values.

## Definition of Done

The migration is complete when all are true:

1. PyTorch pipeline reproduces paper-target architecture and data contract.
2. End-to-end training/evaluation runs successfully on URBAN_SED with expected artifacts.
3. Parity report is produced and accepted.
4. New repository workflows run independently without TensorFlow/Keras.
5. Documentation and scripts point to the PyTorch path by default.

## Fast-Start Execution Order

1. Implement and validate feature extraction parity.
2. Implement and validate SB_CNN_SED model parity.
3. Implement trainer + evaluator + logging.
4. Run full reproduction experiment.
5. Produce parity report.
6. Finalize release in the new repository with parity report and reproducibility artifacts.

## Ownership Template

Use this table to assign work before execution:

- Data pipeline parity owner:
- Model parity owner:
- Training/eval parity owner:
- Reproducibility and manifests owner:
- Documentation owner:
- Reviewer(s):

## Suggested Milestones

- M1 (Week 1): Data + model parity validated on small subset.
- M2 (Week 2): Full training/eval run complete, artifacts generated.
- M3 (Week 3): Parity report finalized, CLI and configs stabilized in new repo.
- M4 (Week 4): First reproducible release tagged and documentation finalized.
