# NymeriaPlus regional motion experiment

**Measured body movement improves short-horizon head pose prediction on continuous recordings.** Most of the large gain over raw BAF comes from the headset correction. The strongest additional evidence comes from chest and hand features together. The experiment cannot establish which individual joint causes the gain or whether CSI can recover it.

## Our frozen BAF

We used the full-horizon December 8 BAF checkpoint on the outside-cut release. We sampled every fifth tick within continuous segments, keeping complete 26-tick head histories, five observed regional poses and five valid future labels. The ridge trained on 59,821 windows from 14 people, selected penalties on 23,556 windows from six others and scored 36,630 windows from eight held-out people. Each viewer receives equal weight and their recordings share that weight equally. Errors are Euclidean position in mm and shortest quaternion angle in degrees, averaged over 40, 80, 120, 160 and 200 ms.

| Inputs | Mean mm | Mean degrees | 200 ms mm | 200 ms degrees |
|---|---:|---:|---:|---:|
| Frozen BAF | 23.785 | 3.882 | 40.039 | 6.326 |
| Head correction | 11.202 | 2.182 | 21.243 | 4.116 |
| Head + chest and hands | 10.759 | 2.133 | 20.304 | 4.017 |
| Head + feet | 11.188 | 2.179 | 21.171 | 4.107 |
| Head + both regions | 10.748 | 2.133 | 20.265 | 4.012 |
| Head + both regions shuffled during fitting | 11.222 | 2.185 | 21.279 | 4.121 |

| Horizon | Extra mm saved by body | Extra degrees saved by body |
|---|---:|---:|
| 40 ms | 0.064 | 0.0066 |
| 80 ms | 0.189 | 0.0215 |
| 120 ms | 0.387 | 0.0443 |
| 160 ms | 0.655 | 0.0723 |
| 200 ms | 0.978 | 0.1041 |

All eight viewers improved on both horizon averages. Paired viewer bootstrap 95% intervals for the mean reductions were 0.262–0.702 mm and 0.031–0.071°. These intervals reflect only held-out viewer sampling with fixed models. Overlapping windows are dependent. The previous study already examined these viewers, so a fresh cohort would be useful for confirmation.

## What explained the discrepancy

* **Training size.** Keeping the continuous validation and test sets fixed, five random training draws of 954 windows each reversed the gain every time. Across draws, head-only averaged 11.399 mm and 2.259°, and full averaged 11.883 mm and 2.371°. The wider regression is sensitive to data scarcity. This control isolates sample count within the revised framework.
* **Event selection.** The old cohort required an observed body onset, a quiet head and a subsequent head onset established from future labels. Its 954 training, 359 validation and 508 test decisions represent a different prediction problem. On those exact frozen predictions, head-only and full scored 20.638 vs 22.546 mm and 4.049 vs 4.425° at 200 ms. The full model also lost on the 50–1000 ms average. The event replay uses viewer weighting, while the old exported table pooled origins. Shuffling here is within short clips and can leave near-duplicates. The continuous negative control shuffles within recordings.
* **Features.** Both December manifests selected R_LowerLeg, L_LowerLeg, R_Foot and L_Foot by onset statistics. This excluded the most useful region in our matched tests. The earlier encoder used pelvis-based features with single-step velocities and a GRU. Our new features use 1, 2 and 4 tick differences. They preserve chest translation and rotation, express hands relative to the moving chest, and use the current left foot basis for both feet. Turn agreement uses signed world-Z turns without assuming common origins or headings. The 27 head features include gravity and turn history. Upper and lower regions add 60 and 48 features respectively. The feet arm differs from the historical four-joint encoder.
* **Framework.** Our old residual changed internal expert states during 30 Hz autoregression and used ROI supervision. Its HMD control zeroed the auxiliary branch. The new control explicitly predicts pose errors from head motion. Our continuous run retains the 30 Hz BAF, starts each window with fresh confidence and anchors at its first observed pose. It resamples only past observations and interpolates the six predicted steps onto the five native horizons. The reference uses 25 observed samples and five direct expert outputs with an HMD adapter and gated refinement. Body benefits survive both backbones. The runs also differ in data cuts, training and anchoring, so their absolute error gap cannot be assigned solely to architecture.
* **Processing.** No specific timestamp or quaternion bug was established. Both pipelines separate causal inputs from retrospective labels. The event adapter converts clip-local WXYZ poses to decision-local XYZW before fitting. The two sensor worlds remain separate. Ridge uses standardized training features and a left rotation correction per horizon. Validation selects separate translation and rotation penalties from off, 1, 0.1 and 0.01 shared across horizons. Test data never select a penalty.

## Reference replication

Adin's saved notebook and logs show 30 epochs for each backbone with validation checkpoint selection. At 200 ms the saved BAF and MotionTransformer scores were 18.608 mm / 5.063° and 19.521 mm / 6.172°. MotionTransformer had lower translation error at 40 and 80 ms. We used the frozen BAF and HMD checkpoints, independently fitted the regional regressions and matched the chart's final 200 ms point within 0.001 mm and 0.001°. No backbone was retrained. Adin's files were read only.

| Reference stage | Five-horizon mm | Five-horizon degrees |
|---|---:|---:|
| BAF | 9.338 | 3.043 |
| BAF + HMD adapter and gated refinement | 7.397 | 1.946 |
| Also head-only ridge | 7.365 | 1.946 |
| Instead fit full regional ridge on refined HMD | 7.208 | 1.927 |

The reference ridge used 33,086 fusion-fit, 131,996 validation and 202,849 test windows. The matched body increments were 2.13% and 0.96%, with all eight viewers improving on both averages. At 200 ms they were 0.401 mm and 0.037°. The supplied paper and slides compare the combined system to BAF. Their streaming and image quality outcomes are outside this test.

## Reproduction on tonic_lab

Run from the updated repository. Use a fresh directory under Eason. The completed run is in `/home/tonic/Projects/NSTC/EXTRA-DISC/Eason/regional_20261217`. Its `own/full.npz` is the fitted correction for our continuous pipeline. Use `regional.refine_forecast` with native histories ordered T8, L_Hand, R_Hand, L_Foot, R_Foot, a decision-head-local XYZ/XYZW forecast and matching horizons. The cache exporter produces that local forecast. The original event launcher remains unchanged.

```bash
set -eu
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
py=/home/tonic/Jupyter/envs/nstc/bin/python
lab=/home/tonic/Projects/NSTC
old=$lab/EXTRA-DISC/Eason/nymeria_joint_50_1000_20261208_v1
ref=$lab/Jupyter/Adin/FINAL/BodyAssisted_ViewPortPrediction
out=$(mktemp -d "$lab/EXTRA-DISC/Eason/regional_XXXXXXXX")
$py -B -m baf_roi_joint.continuous_cache "$old" "$out/own_cache"
$py -B -m baf_roi_joint.regional_eval continuous "$out/own_cache" "$out/own"
$py -B -m baf_roi_joint.size_control "$out/own_cache" "$out/size.json"
$py -B -m baf_roi_joint.regional_eval events "$old" "$out/events"
$py -B -m baf_roi_joint.reference_cache "$ref" "$out/cache"
$py -B -m baf_roi_joint.regional_eval continuous "$out/cache" "$out/continuous"
```

Run `python docs/regional/summary.py` locally for paired intervals from the included aggregate results. Each counts array lists viewers, recordings and windows. Within each report, viewer order is fixed across arms. The two error columns are mm and degrees. The saved shuffled arm is a diagnostic only.
