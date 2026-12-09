"""Persist a validation-only choice so notebooks 04–06 evaluate and deploy the same fit."""
import io
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from nymeria02.data import _json_sha, _sha
from nymeria02.project import read_json, stage_lock, write_json
from pose_fusion.experiment import _open_fit, evaluate_project, fit_project
from pose_fusion.regression import TIE_TOL


def _selection(project, lead, fit):
    run = Path(project.run_dir).resolve()
    model = read_json(fit / "model.json")
    overall = pd.read_csv(fit / "val" / "overall.csv").set_index("variant", verify_integrity=True)
    scores = {arm: float(overall.at[arm, "pose_score_03"]) for arm in ("hmd_adapter", *model["arms"])}
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError("Expected a finite validation pose score for each eligible model.")
    body_arms = [name for name, arm in model["arms"].items() if set(arm["blocks"]) - {"head"}]
    best_body = min(scores[arm] for arm in body_arms)
    tied = [arm for arm in body_arms if scores[arm] <= best_body + TIE_TOL]
    body = min(tied, key=lambda arm: sum(model["feature_widths"][b] for b in model["arms"][arm]["blocks"]))
    chosen = model["selected"]
    primary = "hmd_adapter" if scores["hmd_adapter"] <= scores[chosen] + TIE_TOL else chosen
    doc = dict(format="project02-validation-selection-v1", study_id=project.corpus.study_id, run_id=run.name,
               source_partition=project.corpus.study["partition_mode"], replay_cuts_sha256=project.corpus.cut_sha256,
               lead_dir=lead.resolve().relative_to(run).as_posix(), fit_dir=fit.resolve().relative_to(run).as_posix(),
               fit_sha256=_sha(fit / "fit_complete.json"), primary_variant=primary, body_candidate=body,
               selection_split="val", selection_metric="pose_score_03", validation_scores=scores)
    doc["selection_id"] = _json_sha(doc)
    return doc


def train_pipeline(project):
    """Stage 03. Fit/reuse the original neural predictors and train the regional residuals."""
    from leadcue.training import fit_lead_corrections
    from nymeria02.training import fit_experts, fit_fusion
    run = Path(project.run_dir)
    with stage_lock(run):
        if not (run / "fitted" / "hmd_adapter.pt").is_file():
            fit_experts(project.corpus, run, project.settings)
            fit_fusion(project.corpus, run, project.settings)
    lead = fit_lead_corrections(project, {})
    fit = fit_project(project, lead)
    doc = _selection(project, lead, fit)
    with stage_lock(run):
        write_json(run / "linear_pipeline" / "selection.json", doc)
    return lead, fit, doc


def load_selection(project):
    """Open the completed stage 03 selection for this study, run and fit."""
    run = Path(project.run_dir).resolve()
    path = run / "linear_pipeline" / "selection.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run notebook 03 to create {path}.")
    doc = read_json(path)
    if (doc.get("study_id") != project.corpus.study_id or doc.get("run_id") != run.name
            or doc.get("selection_id") != _json_sha({k: v for k, v in doc.items() if k != "selection_id"})):
        raise ValueError("The saved selection does not match the current Project02 run. Rerun notebook 03.")
    lead, fit = [(run / doc[name]).resolve() for name in ("lead_dir", "fit_dir")]
    if not lead.is_relative_to(run) or not fit.is_relative_to(lead):
        raise ValueError("The selection refers to paths outside its Project02 fit.")
    with stage_lock(fit):
        _open_fit(project, lead, fit)
        if _selection(project, lead, fit) != doc:
            raise ValueError("The validation result or selected fit changed. Rerun notebook 03.")
    return lead, fit, doc


def benchmark(project):
    """Stage 04. Evaluate the fixed selection and publish clearly labeled test tables."""
    from nymeria02.training import _atomic
    lead, fit, selection = load_selection(project)
    test = evaluate_project(project, lead, fit, role="test")
    with stage_lock(fit):
        report = read_json(test / "report.json")
        if report["identity"]["role"] != "test" or report["identity"]["fixed_fit"] != selection["fit_sha256"]:
            raise ValueError("The benchmark report does not match the selected fit and test split.")
        # Label the split inside the exported CSVs as well as in their names.
        def save_bundle(path):
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
                manifest = dict(split="test", source_partition=project.corpus.study["partition_mode"],
                                replay_cuts_sha256=project.corpus.cut_sha256, study_id=project.corpus.study_id,
                                selection=selection, report=report["identity"],
                                aggregation="equal sessions within viewer, equal viewers and five horizons")
                z.writestr("test_manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
                for name in sorted(report["files"]):
                    table = pd.read_csv(test / name)
                    table.insert(0, "split", "test")
                    stream = io.StringIO()
                    table.to_csv(stream, index=False)
                    z.writestr("test_" + name, stream.getvalue())
        _atomic(test / "Project02_test_results.zip", save_bundle)
    return test
