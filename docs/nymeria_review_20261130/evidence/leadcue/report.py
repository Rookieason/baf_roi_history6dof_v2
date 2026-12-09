"""Paired forecast errors at the same decisions, stratified by observed motion onset."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nymeria02 import report as pose_report
from nymeria02.project import read_json, stage_lock, write_json
from nymeria02.training import _atomic, _progress
from .cues import STRATA, classify_windows
from .training import load_lead_models


BASE = "hmd_adapter"
COMPARISONS = (("hmd_correction", BASE), ("body_correction", BASE),
               ("body_correction", "hmd_correction"))
POSITION_TOL_MM = .001
ROTATION_TOL_DEG = .0001
ERRORS = ("position_error_mm", "rotation_error_deg")
PAIRED = ("delta_position_mm", "delta_rotation_deg",
          "fraction_lower_position_error", "fraction_higher_position_error",
          "fraction_lower_rotation_error", "fraction_higher_rotation_error")
USAGE = ("mean_position_gate", "mean_rotation_gate",
         "mean_applied_position_mm", "mean_applied_rotation_deg",
         "fraction_unchanged_position", "fraction_unchanged_rotation")
TABLES = ("session_horizon", "participant_horizon", "cohort_horizon",
          "paired_participant_horizon", "paired_cohort_horizon",
          "correction_usage_participant", "correction_usage_cohort", "support")


def _errors(pred, truth):
    pos, rot = pose_report.pose_errors(pred, truth)
    return np.stack((1000 * pos, rot), axis=-1)


def _score_batches(project, role, predict_base, models, thresholds):
    options = project.evaluation
    corpus = project.corpus
    horizons = list(corpus.horizons_ms)
    planned = corpus.counts(role, stride=options["stride"], max_windows=options["max_windows"])
    errors, paired, usage = {}, {}, {}
    seen = 0
    with torch.inference_mode(), _progress(f"Score paired {role} forecasts", planned,
                                            {"progress": project.settings.get("progress", True)}) as bar:
        for batch in corpus.batches(role, shuffle=False, **options):
            pid, sid = batch["participant_id"], batch["sequence_id"]
            h, b = (torch.as_tensor(batch[key], device=project.device, dtype=torch.float32)
                    for key in ("hmd", "body"))
            labels = np.asarray(classify_windows(h, b, thresholds))
            if labels.shape != (len(h),) or not np.isin(labels, STRATA).all():
                raise ValueError("Each history must receive exactly one supported onset label.")
            masks = {"all": slice(None)}
            masks.update({key: labels == key for key in np.unique(labels)})
            truth = batch["target"]
            base = predict_base(h, b)
            base_np = base.detach().cpu().numpy()
            scores = {BASE: _errors(base_np, truth)}
            for name, model in models.items():
                result = model(h, b, base, thresholds)
                pred = result["pose"].detach().cpu().numpy()
                gates = result["gates"].detach().cpu().numpy()
                if gates.shape != (len(h), len(horizons), 2) or not np.isfinite(gates).all() or (
                        (gates < 0) | (gates > 1)).any():
                    raise ValueError(f"Invalid position/rotation gates for {name}")
                applied = _errors(pred, base_np)
                small = applied <= np.array([POSITION_TOL_MM, ROTATION_TOL_DEG])
                values = np.concatenate((gates, applied, small), axis=-1)
                for label, mask in masks.items():
                    pose_report._accumulate(usage, (name, label, pid, sid), values[mask])
                scores[name] = _errors(pred, truth)
            for name, values in scores.items():
                for label, mask in masks.items():
                    pose_report._accumulate(errors, (name, label, pid, sid), values[mask])
            for candidate, reference in COMPARISONS:
                delta = scores[candidate] - scores[reference]
                dp, dr = delta[..., 0], delta[..., 1]
                values = np.stack((dp, dr, dp < -POSITION_TOL_MM, dp > POSITION_TOL_MM,
                                   dr < -ROTATION_TOL_DEG, dr > ROTATION_TOL_DEG), axis=-1)
                for label, mask in masks.items():
                    pose_report._accumulate(paired, (candidate, reference, label, pid, sid), values[mask])
            seen += len(h)
            bar.update(len(h))
    if not seen or seen != planned:
        raise ValueError(f"{role} contained {seen} of {planned} expected paired decisions.")
    return errors, paired, usage


def _tables(project, scores, pairs, usage):
    leads = project.corpus.horizons_ms
    levels = ("all", *STRATA)
    sessions, participants, cohort = pose_report._aggregate(scores, ["variant", "stratum"], ERRORS, leads)
    _, pair_people, pair_cohort = pose_report._aggregate(pairs, ["variant", "reference", "stratum"], PAIRED, leads)
    _, usage_people, usage_cohort = pose_report._aggregate(usage, ["variant", "stratum"], USAGE, leads)
    # Expose both numbers of people and fractions of windows. A recording with many
    # overlapping windows must not determine the cohort estimate by itself.
    signs = pair_people.assign(
        participants_higher_position_error=pair_people.delta_position_mm.gt(POSITION_TOL_MM),
        participants_higher_rotation_error=pair_people.delta_rotation_deg.gt(ROTATION_TOL_DEG))
    keys = ["variant", "reference", "stratum", "horizon_ms"]
    counts = signs.groupby(keys, as_index=False)[["participants_higher_position_error",
                                                   "participants_higher_rotation_error"]].sum()
    pair_cohort = pair_cohort.merge(counts, on=keys, validate="one_to_one")
    support = cohort.loc[(cohort.variant == BASE) & (cohort.horizon_ms == leads[0]),
                         ["stratum", "windows", "sessions", "participants"]]
    support = support.set_index("stratum").reindex(levels, fill_value=0).reset_index()
    if support.iloc[1:].windows.sum() != support.iloc[0].windows:
        raise ValueError("Onset labels did not partition all paired decisions.")
    return dict(zip(TABLES, (sessions, participants, cohort, pair_people, pair_cohort,
                             usage_people, usage_cohort, support)))


def evaluate_lead_corrections(project, folder, role="test"):
    """Score a fitted triplet; return its evaluation directory. Accepts val or test."""
    if role not in ("val", "test"):
        raise ValueError("Evaluation role must be val or test.")
    folder = Path(folder)
    predict_base, models, thresholds = load_lead_models(project, folder)
    if set(models) != {"hmd_correction", "body_correction"}:
        raise ValueError("Expected the matched HMD and body correction checkpoints.")
    for model in models.values():
        model.eval()
    signature = dict(fit_manifest_sha256=pose_report._sha(folder / "complete.json"),
                     study_id=project.corpus.study_id, role=role, evaluation=project.evaluation,
                     device=str(project.device), report_code_sha256=pose_report._sha(Path(__file__)),
                     aggregation_code_sha256=pose_report._sha(Path(pose_report.__file__)))
    dest = folder / "evaluation" / role / pose_report._digest(signature)
    dest.mkdir(exist_ok=True, parents=True)
    marker = dest / "report.json"
    with stage_lock(dest):
        if marker.exists():
            previous = read_json(marker)
            files = previous.get("files", {})
            if previous.get("identity") == signature and set(files) == {f"{n}.csv" for n in TABLES} and all(
                    (dest / n).is_file() and pose_report._sha(dest / n) == digest for n, digest in files.items()):
                return dest
        scores, pairs, usage = _score_batches(project, role, predict_base, models, thresholds)
        tables = _tables(project, scores, pairs, usage)
        checksums = {}
        for name, table in tables.items():
            path = dest / (name + ".csv")
            _atomic(path, lambda f: table.to_csv(f, index=False))
            checksums[path.name] = pose_report._sha(path)
        write_json(marker, dict(identity=signature, files=checksums, strata=["all", *STRATA],
                                units={"position": "mm", "rotation": "degree"},
                                paired_delta="candidate error minus reference error",
                                weighting="mean per recording, then equal recordings per viewer, then equal viewers",
                                zero_support="See support.csv. Undefined group means are omitted.",
                                history_only_strata=True, future_motion_required=False,
                                thresholds=thresholds, position_tolerance_mm=POSITION_TOL_MM,
                                rotation_tolerance_deg=ROTATION_TOL_DEG,
                                unchanged_definition="applied pose delta from frozen hmd_adapter within tolerance",
                                harm_definition="error exceeds its paired reference by more than tolerance"))
    return dest
