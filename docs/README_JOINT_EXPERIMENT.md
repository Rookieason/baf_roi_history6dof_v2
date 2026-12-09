# Nymeria joint features inside BAF ROI prediction

`baf_roi_joint` tests whether measured body motion improves future ROI prediction in a retrospective body-before-head cohort. It replaces the CSI encoder with joint features and reuses the existing internal BAF latent residual, original expert output heads, confidence fusion, autoregressive rollout, task loss, and hard partition-center ROI geometry. It does not treat body ground truth as CSI or infer gaze from head pose.

Run code from `/home/tonic/Projects/NSTC/baf_roi_history6dof_v2`. The program rejects output destinations outside `/home/tonic/Projects/NSTC/EXTRA-DISC/Eason`. Nymeria inputs are read-only. Use `python -B` or the launcher to prevent bytecode writes to the source dataset or virtual environment. Generated plots, CSV, video, arrays, checkpoints and logs are ignored by Git.

The first completed run is at:

```text
/home/tonic/Projects/NSTC/EXTRA-DISC/Eason/nymeria_joint_lead_20261208_v1/
```

It used `/home/tonic/Jupyter/envs/nstc/bin/python` on CPU because both checked environments failed CUDA initialization on the host. No driver, system package or virtual environment was modified.

**Run a new experiment**

```bash
bash scripts/run_nymeria_joint.sh all --export-video
```

Defaults are four TRAIN-selected joints, up to 24 positive events per participant, all 20 horizons from 50 through 1000 ms in 50-ms increments, the existing BAF stage defaults, and 20 epochs per residual arm. The completed initial run used an eight-event cap and horizons of 100 and 200 ms; those settings remain recorded in its manifests. No test outcome is used to select an epoch or substitute a better test checkpoint.

Stages can also run independently. Reuse one `JOINT_OUTPUT` for all stages. Analysis and preparation require fresh destinations; training resumes residual epochs or reuses completed arms. The original BAF trainer keeps its existing behavior: an interrupted nonempty baseline directory without a final `baf_roi.pt` requires a fresh run, rather than silently overwriting stage checkpoints.

```bash
export JOINT_OUTPUT=/home/tonic/Projects/NSTC/EXTRA-DISC/Eason/nymeria_joint_NEW
bash scripts/run_nymeria_joint.sh analyze
bash scripts/run_nymeria_joint.sh prepare --events-per-person 8
bash scripts/run_nymeria_joint.sh train --device cpu --threads 4 --residual-epochs 20
bash scripts/run_nymeria_joint.sh report --export-video
bash scripts/run_nymeria_joint.sh plot
bash scripts/run_nymeria_joint.sh pose --device cpu
```

Set `JOINT_PYTHON` to use another existing environment. `--baseline-epochs N` explicitly overrides every original BAF training stage for a development run; omitting it retains the original stage defaults and early stopping. The completed initial run did not override BAF epochs. `--export-video` uses an existing FFmpeg installation and skips clip export if it is unavailable.

The separate full-horizon run uses `/home/tonic/Projects/NSTC/EXTRA-DISC/Eason/nymeria_joint_50_1000_20261208_v1/`. It retains the frozen TRAIN-selected joints, participant folds and eight-event cap. Clips are extended within their original continuous source components to support all horizons. All horizons and methods use the same origins; the plotter rejects changing cohorts or missing points. Both residual arms train and select checkpoints using all requested horizons together. The original BAF next-step training remains unchanged.

**Analysis and selection**

The adapter reads the existing `nymeria-outside-motion-prepared/dataset.json`, native 25-Hz segments, hardware clock provenance, and participant splits. All 23 XSens segments are inspected; XSens Head and Neck are excluded from candidate selection so another head tracker cannot masquerade as independent body information. Motion channels are world translation, articulation relative to a moving pelvis, and world angular speed. Common translation/turn is removed in the articulation channel.

Activity thresholds are TRAIN-only medians of participant p75 speeds with declared noise floors. A body onset needs a quiet period and two consecutive high observations. The head must remain below the low threshold through body confirmation. Candidate head activity rises are sought 120–600 ms later. Positive lag correlation means earlier body activity paired with later head activity; it is descriptive, not a causal or conditional-information test. `review/audit.json` additionally checks that every extracted event's annotated head rise is the first following detected head onset.

Reference head onset uses retrospective target head poses, rather than the causal head estimator, to avoid explaining estimator delay as body lead. A conservative usable lead subtracts the 40-ms body confirmation delay and at least 40 ms of head reference support uncertainty. Extracted positives require at least 40 ms remaining. These are threshold crossings, not proof that the head was physically motionless; inspect the recorded thresholds and raw-speed plots.

Joint ranking uses only training matching fractions with minimum event/participant support. The same frozen joint list and thresholds are applied to validation and test. Retrospective positive selection uses future labels to define the experimental population; it is not a deployable event selector. Negative body initiations are retained in the analysis tables, but the training/evaluation cohort contains positives only. An unconditional false-alarm/harm study is a separate experiment.

The selected joints and actual participant/event counts are recorded under the output directory in `analysis/analysis.json` and `review/audit.json`. A participant without a retained event does not contribute to this conditional cohort; their fold is never reassigned. Repeated events and neighboring joint detections are deduplicated by source/head event, and overlapping clip intervals from the same source are merged. Event/time indices and source hashes remain in the catalog.

**Segmentation and features**

Each clip retains roughly 1.24 s before the body onset and at least 1 s after the reference head onset, within one existing continuous outside-cut component. Histories and targets never cross the component boundary. All retained decisions fall after body confirmation and before head onset. Native source bounds, validity masks, interpolation flags, source identities and original timestamps are preserved in the extracted NPZ files.

The baseline uses the existing 30-frame/30-Hz BAF contract, sampled from the past native 25-Hz causal HMD grid. This does not create additional raw measurements. True future poses and centered behavior labels are supervision only. The canonical head adapter already establishes the ROI convention: metres, +X forward, +Z up, yaw/pitch/roll. A fixed clip-relative translation/yaw transform is applied consistently to HMD input and targets.

`baf_roi_joint.features.joint_features()` is the independent feature-processing function. It consumes one observed history, validity masks and actual body donor timestamps, returning `[25, selected_joints, 12]` features and a mask. Features are root-relative positions, orientations in the final observed root basis, backward linear velocities and backward angular velocities. The HMD world is never subtracted from the independent XSens world. Repeated/unsupported donors and the first derivative sample are masked. Feature normalization is fitted on retained training histories only.

The joint encoder is an MLP over the selected joints and masks, followed by a temporal GRU. Its context replaces the heatmap context in the same bounded, zero-initialized Focused/Explorer latent residual heads. Only the auxiliary encoder and residual heads update. Targets and completed BAF forecasts are excluded from the model's input whitelist. Missing joint input and globally zero residual projections dispatch to exact original BAF predictions for hard-ROI boundary parity.

Three models share the same BAF checkpoint, selected origins, horizons, geometry and labels: original BAF; an HMD-only residual of identical capacity with joint values/masks removed; and the joint-conditioned residual. Both residual arms use the same ROI loss and validation recording-macro hard IoU criterion, including epoch zero. A fourth test arm permutes whole joint histories within the same original recording using the frozen joint checkpoint. It is a negative control, not another fitted model.

**ROI scope and interpretation**

The default scene is an explicitly synthetic three-cube partition proxy using the repository's 8×8×8 grid and 110-degree center-cone visibility rule. Cube centers are at x=2 m, y=−1.5/0/1.5 m, z=1.3 m in the clip's head reference. It is not reconstructed object visibility, eye gaze, SSIM, or rendered streaming QoE from Nymeria. Real object geometry requires another declared scene adapter.

Read each arm's `complete.json` before interpreting test metrics. If it selects epoch zero, the selected residual retains BAF exactly and provides no learned improvement. Report that outcome rather than substituting the best trained test checkpoint. A null result from this cohort, proxy geometry, horizon range and architecture does not establish that body motion has no predictive information.

**Outputs and verification**

| Relative path under the output directory | Content |
|---|---|
| `analysis/joint_summary.csv` | All candidate joints/channels, split support, onset matches and lead summaries |
| `analysis/lag_correlations.csv` | Segment-level positive and negative lag correlations |
| `analysis/all_events.csv`, `analysis/analysis.json` | Positive/negative candidate events and frozen TRAIN-selected joints |
| `dataset/segments/` | Extracted native arrays and timestamp provenance |
| `dataset/baf_cache/` | Existing BAF cache schema and original behavior supervision |
| `dataset/frozen/`, `dataset/frozen_manifest.json` | Causal features, frozen baseline references and separated labels |
| `models/baf/`, `models/hmd/`, `models/joint/` | Original BAF and residual checkpoints, training histories, selected epochs |
| `evaluation/summary.csv`, `evaluation/paired.csv` | Pooled and balanced ROI/pose metrics and participant-paired effects |
| `evaluation/per_origin.csv` | Matched decisions/horizons, TP/FP/FN, pose errors and changed masks |
| `evaluation/pose_metrics.csv` | Position/rotation mean and p95 errors and accuracy thresholds in explicit mm/degrees |
| `evaluation/pose_predictions.csv`, `pose_export.json` | Fixed BAF/control/joint predicted and GT XYZ, yaw/pitch/roll and WXYZ quaternions with hardware timecodes and reproducibility checks |
| `plots/01_roi_metrics_50_1000ms.png`, `.pdf` | Pooled/recording-macro IoU, micro F1 and coverage across all 20 horizons |
| `plots/02_pose_errors_50_1000ms.png`, `.pdf` | Position and orientation prediction errors |
| `plots/03_paired_effects_50_1000ms.png`, `.pdf` | Participant-paired IoU changes, confidence intervals, FP/FN and changed masks |
| `plots/04_joint_control_and_support_50_1000ms.png`, `.pdf` | Correct/shuffled joint control and empty ground-truth support |
| `plots/05_training_diagnostics_50_1000ms.png`, `.pdf` | Training loss, validation IoU and selected epochs |
| `plots/horizon_metrics.csv`, `paired_horizon_effects.csv`, `manifest.json` | Numeric plot inputs, paired effects, origin checks and hashes |
| `plots/index.html` | Local gallery linking all PNG/PDF plots and numeric tables |
| `review/event_catalog.csv` | Original session, source ticks, event lead and approximate Explorer video time |
| `review/event_*.png`, `.pdf`, `.mp4` | Up to two TRAIN/validation timelines and short source-video clips per selected joint |
| `review/background_head_transitions.csv` | Head-transition frequency on an independent quiet-head opportunity grid |
| `review/audit.json`, `progress.json`, `training.log` | Event checks, run state and logs |

Explorer video timestamps use an affine mapping from the release's verified cut endpoints and can extrapolate outside the reserved cut. Verify the mapping visually before assigning activity semantics. Plot examples are selected from TRAIN/validation by the conservative lead criterion; test results do not choose illustration cases.

```bash
PYTHONDONTWRITEBYTECODE=1 /home/tonic/Jupyter/envs/nstc/bin/python -B \
  -m unittest discover -s tests -p test_joint_experiment.py -v
```

The tests exercise physical feature units, frame/translation invariance, source-time causality, invalid and held observations, onset confirmation, lag direction, target exclusion, the body-independent HMD control, frozen-expert gradients, exact fallback and the original heatmap interface. They verify software contracts, not research accuracy.
