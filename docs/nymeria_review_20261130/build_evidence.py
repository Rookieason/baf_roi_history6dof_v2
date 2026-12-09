"""Extract review evidence and plot existing results; never fit or select models."""
from pathlib import Path
import csv
import hashlib
import io
import json

ROOT = Path(__file__).resolve().parent
snapshot = json.loads((ROOT / "evidence_snapshot.json").read_text(encoding="utf-8"))
files = snapshot["files"]
manifest = {}


def export(suffix, name):
    matches = [(p, v) for p, v in files.items() if p.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError((suffix, len(matches)))
    remote, item = matches[0]
    path = ROOT / "evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(item["text"], encoding="utf-8", newline="")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != item["sha256"]:
        raise ValueError(f"Source hash mismatch: {remote}")
    manifest[name] = {"remote_path": snapshot["remote_root"] + "/" + remote,
                      "sha256": actual}
    return item["text"]


test = "/pose_fusion/a75b9f98928cdcf9/test/"
for filename in ["overall.csv", "paired_overall.csv", "paired_participant_overall.csv",
                 "cohort_horizon.csv", "paired_cohort_horizon.csv", "support.csv", "report.json"]:
    export(test + filename, filename)
export("/linear_pipeline/selection.json", "selection.json")
export("/lead_cue/92fcfa6903627dbf/thresholds.json", "thresholds.json")
export("/test/baf_region_figures/baf_and_regions_by_horizon.csv", "baf_and_regions_by_horizon.csv")
export("/joint_baf/motion/8ce2a971ef4a9e32552a9e91c2a83be8286ce76fc6b1339056d165750c68b56a/by_horizon.csv", "joint_baf_by_horizon.csv")
for suffix in ["leadcue/cues.py", "leadcue/report.py", "pose_fusion/features.py",
               "pose_fusion/report.py", "stream_pose/workflow.py"]:
    export("/" + suffix, suffix)
event_suffix = "/upper_lower_onset_20230620_s1_alison_carter_act3_8fqa3z_seg001_tick14585_p85_floor0.1.csv"
export(event_suffix, "foot_onset_example.csv")
export("/Project04_Nymeria_Event_Timelines/outputs_five_frame/live_engine/b29066f8e6d3fb8cf198/report/paired.csv", "streaming_fixed_lod_paired.csv")
export("/Project04_Nymeria_Event_Timelines/outputs_joint_grid/live_engine/5360ea89f8eff5218633ef4f/report/paired.csv", "streaming_joint_grid_paired.csv")
export("/Project05_Scene_Aware_Streaming/outputs_scene_aware/live_engine/0c1dd03983b67b85a767/report/common_support/9f0136943ce66dad/paired.csv", "scene_common_support_paired.csv")
export("/Project05_Scene_Aware_Streaming/outputs_scene_aware/live_engine/0c1dd03983b67b85a767/report/common_support/9f0136943ce66dad/support.csv", "scene_common_support_support.csv")

for label, suffix in [("project01_event_notebook.txt", "/02_Prepare_Pose_Windows_and_Train_Only_Velocities.ipynb"),
                      ("project02_benchmark_notebook.txt", "/04_Compare_Head_Forecasts.ipynb")]:
    match = [(p, c) for p, c in snapshot["notebooks"].items() if p.endswith(suffix)]
    if len(match) != 1:
        raise ValueError(suffix)
    path, cells = match[0]
    content = "Remote notebook: " + snapshot["remote_root"] + "/" + path + "\n\n"
    content += "\n\n".join(c["type"].upper() + "\n" + c["source"] +
                            ("\n\nSAVED TEXT OUTPUT\n" + c["output"] if c["output"] else "")
                            for c in cells)
    (ROOT / "evidence" / label).write_text(content, encoding="utf-8")

report = json.loads((ROOT / "evidence/report.json").read_text())
checked = 0
for name, expected in report["files"].items():
    local = ROOT / "evidence" / name
    if local.is_file():
        assert hashlib.sha256(local.read_bytes()).hexdigest() == expected, name
        checked += 1

rows = list(csv.DictReader(io.StringIO((ROOT / "evidence/overall.csv").read_text())))
base = next(r for r in rows if r["variant"] == "head_only")
summary = {"comparison": "same residual method with different observed feature blocks",
           "test_participants": 8, "test_sessions": 9, "test_overlapping_windows": 182685,
           "aggregation": "equal recordings within viewer, equal viewers, equal five horizons",
           "models": []}
for row in rows:
    out = {k: row[k] for k in ["variant", "position_mm", "rotation_deg", "pose_score_03"]}
    for metric in ["position_mm", "rotation_deg", "pose_score_03"]:
        out[metric] = float(out[metric])
        out[metric + "_reduction_pct_vs_head_only"] = 100 * (1 - out[metric] / float(base[metric]))
    summary["models"].append(out)
summary["verified_test_report_hashes"] = checked
(ROOT / "derived_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
(ROOT / "evidence_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

curves = list(csv.DictReader((ROOT / "evidence/cohort_horizon.csv").open()))
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
labels = {"head_only": "Head only (matched control)", "upper_only": "Head + upper body",
          "lower_only": "Head + lower body", "body_no_corr": "Head + both regions"}
for name, label in labels.items():
    selected = [r for r in curves if r["variant"] == name]
    for ax, metric in zip(axes, ["position_mm", "rotation_deg"]):
        ax.plot([int(r["horizon_ms"]) for r in selected], [float(r[metric]) for r in selected],
                marker="o", markersize=3, label=label)
for ax, ylabel in zip(axes, ["Position error (mm)", "Orientation error (degrees)"]):
    ax.set(xlabel="Forecast horizon (ms)", ylabel=ylabel, xticks=[40, 80, 120, 160, 200])
    ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.suptitle("Existing Nymeria test results: 8 viewers, 182,685 overlapping windows\n"
             "Equal viewer and recording weights; curves alone do not establish body-before-head timing", fontsize=10)
fig.savefig(ROOT / "matched_body_ablation.png", dpi=180)
fig.savefig(ROOT / "matched_body_ablation.pdf")
plt.close(fig)
print(json.dumps({"exported_sources": len(manifest), "verified_report_files": checked,
                  "body_score_reduction_pct": next(r for r in summary["models"]
                  if r["variant"] == "body_no_corr")["pose_score_03_reduction_pct_vs_head_only"]}))
