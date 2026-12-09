"""Paired, participant-balanced evaluation of relative six-degree-of-freedom head poses."""
import numpy as np
import pandas as pd


HORIZONS_MS = (40, 80, 120, 160, 200)
METRICS = ("position_mm", "rotation_deg", "pose_score_03")
BASELINES = {"hmd_adapter": "hmd_adapter", "hmd_correction": "base",
             "body_correction": "body_correction"}
FEATURE_BLOCKS = ("head", "upper", "lower", "upper_corr", "lower_corr")


def _valid_pose_rows(poses):
    norms = np.linalg.norm(poses[..., 3:], axis=-1)
    # Notebook 03 accepts small deviations from unit length and normalizes before scoring.
    return np.isfinite(poses).all(axis=(1, 2)) & (np.abs(norms - 1.) <= .02).all(axis=1)


def physical_errors(pred, target):
    """Per window and horizon return position in mm, SO(3) geodesic in degrees and 03 score."""
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if pred.ndim != 3 or pred.shape[-1] != 7 or pred.shape != target.shape:
        raise ValueError("Supply aligned [window, horizon, 7] position and XYZW forecasts and targets.")
    def unit_quaternions(poses):
        quat = poses[..., 3:]
        norm = np.linalg.norm(quat, axis=-1, keepdims=True)
        if not np.isfinite(poses).all() or (np.abs(norm - 1.) > .02).any():
            raise ValueError("Pose errors require finite positions and unit XYZW quaternions.")
        return quat / norm
    p, q = unit_quaternions(pred), unit_quaternions(target)
    q = np.where((p * q).sum(axis=-1, keepdims=True) < 0., -q, q)
    rotation = np.rad2deg(4. * np.arctan2(np.linalg.norm(p - q, axis=-1), np.linalg.norm(p + q, axis=-1)))
    position = 1000. * np.linalg.norm(pred[..., :3] - target[..., :3], axis=-1)
    return np.stack((position, rotation, position / 100. + rotation / 15.), axis=-1)


def _identities(data, n):
    cols = ("participant_id", "sequence_id", "segment_id", "tick")
    if any(np.shape(data[name]) != (n,) for name in cols):
        raise ValueError("Provide one participant, sequence, segment and tick for each decision.")
    ids = pd.DataFrame({name: data[name] for name in cols})
    if ids.isna().any().any() or ids.duplicated(["segment_id", "tick"]).any():
        raise ValueError("Missing identity or duplicate (segment_id, tick) in the paired decisions.")
    seqs = ids[["participant_id", "sequence_id"]].drop_duplicates()
    segs = ids[["sequence_id", "segment_id"]].drop_duplicates()
    if seqs.sequence_id.duplicated().any() or segs.segment_id.duplicated().any():
        raise ValueError("Every segment must belong to one sequence and every sequence to one viewer.")
    return ids


def _cohort(people, by):
    averages = {col: (col, "mean") for col in METRICS}
    return people.groupby(by, as_index=False, sort=False).agg(
        participants=("participant_id", "size"), windows=("windows", "sum"),
        sessions=("sessions", "sum"), **averages)


def _paired(people, dimensions):
    """Pair the means within each viewer, then count wins and average the paired differences."""
    keys = ["participant_id", *dimensions]
    if people.duplicated(["variant", *keys]).any():
        raise ValueError("Duplicate participant means before pairing.")
    refs = people.rename(columns={"variant": "reference", "windows": "ref_windows", "sessions": "ref_sessions",
                                  **{col: "ref_" + col for col in METRICS}})
    both = people.merge(refs, on=keys, how="inner", sort=False, validate="many_to_many")
    both = both.loc[both.variant != both.reference].copy()
    if not both.windows.eq(both.ref_windows).all() or not both.sessions.eq(both.ref_sessions).all():
        raise ValueError("Paired means cover different sessions or numbers of windows.")
    win_labels = ("viewers_lower_position", "viewers_lower_rotation", "viewers_lower_score")
    averages = {}
    for metric, wins in zip(METRICS, win_labels):
        delta = "delta_" + metric
        both[delta] = both[metric] - both["ref_" + metric]
        both[wins] = both[delta] < -1e-10
        averages[delta] = (delta, "mean")
        averages[wins] = (wins, "sum")
    paired_keys = ["variant", "reference", *dimensions]
    cohort = both.groupby(paired_keys, as_index=False, sort=False).agg(
        participants=("participant_id", "size"), windows=("windows", "sum"),
        sessions=("sessions", "sum"), **averages)
    individual = both[[*paired_keys, "participant_id", "windows", "sessions",
                       *("delta_" + metric for metric in METRICS)]]
    return individual.reset_index(drop=True), cohort


def evaluate(data, model):
    """Score all variants on the same complete five-horizon windows, with equal viewer votes.

    Session means average decision ticks. Each viewer gives every one of their recordings
    equal weight, and the overall estimate gives the five horizons equal weight. Window
    counts in overall tables count each decision once. Negative paired deltas favor the
    candidate. The support table counts missing inputs and invalid forecasts separately.
    """
    from .regression import predict_delta
    from .runtime import apply_residual

    target = np.asarray(data["target"])
    if target.ndim != 3 or target.shape[1:] != (len(HORIZONS_MS), 7) or not len(target):
        raise ValueError("Expected five target poses for each decision and at least one decision.")
    ids = _identities(data, len(target))
    baselines = {variant: np.asarray(data[key]) for variant, key in BASELINES.items()}
    blocks = {name: np.asarray(data["features"][name]) for name in FEATURE_BLOCKS}
    if any(v.shape != target.shape for v in baselines.values()):
        raise ValueError("Baseline forecasts and ground truth must have identical shapes.")
    if any(v.ndim != 2 or len(v) != len(target) for v in blocks.values()):
        raise ValueError("Each feature block must have one row per decision.")
    variants = [*baselines, *model["arms"]]
    if len(set(variants)) != len(variants):
        raise ValueError("Duplicate forecast variant in the comparison.")

    seq_code, seq_ids = pd.factorize(ids.sequence_id, sort=False)
    owners = ids.set_index("sequence_id").participant_id.to_dict()
    sums = np.zeros((len(seq_ids), len(variants), len(HORIZONS_MS), len(METRICS)))
    counts = np.zeros(len(seq_ids), dtype=np.int64)
    n_input_valid = 0
    for start in range(0, len(target), 2048):
        rows = np.arange(start, min(start + 2048, len(target)))
        valid = _valid_pose_rows(target[rows])
        for values in baselines.values():
            valid &= _valid_pose_rows(values[rows])
        for values in blocks.values():
            valid &= np.isfinite(values[rows]).all(axis=1)
        rows = rows[valid]
        n_input_valid += len(rows)
        if not len(rows):
            continue
        poses = {key: v[rows] for key, v in baselines.items()}
        base = poses["hmd_correction"]
        features = {key: v[rows] for key, v in blocks.items()}
        shared = np.ones(len(rows), dtype=bool)
        for arm in model["arms"]:
            delta = np.asarray(predict_delta(model, features, arm))
            if delta.shape != base.shape[:2] + (6,):
                raise ValueError(f"Unexpected six-dimensional corrections for {arm}.")
            finite = np.isfinite(delta).all(axis=(1, 2))
            pred = np.full(base.shape, np.nan)
            if finite.any():
                pred[finite] = apply_residual(base[finite], delta[finite])
            shared &= _valid_pose_rows(pred)
            poses[arm] = pred
        rows = rows[shared]
        if not len(rows):
            continue
        truth = target[rows]
        errors = np.stack([physical_errors(poses[arm][shared], truth) for arm in variants], axis=1)
        local = seq_code[rows]
        for code in np.unique(local):
            use = local == code
            counts[code] += use.sum()
            sums[code] += errors[use].sum(axis=0)
    matched = int(counts.sum())
    if not matched:
        raise ValueError("No windows have shared finite support across all forecast variants and five horizons.")

    records = []
    for code in np.flatnonzero(counts):
        sid = seq_ids[code]
        means = sums[code] / counts[code]
        for variant, values in zip(variants, means):
            for horizon, mean in zip(HORIZONS_MS, values):
                records.append((variant, owners[sid], sid, horizon, counts[code], *mean))
    sessions = pd.DataFrame(records, columns=["variant", "participant_id", "sequence_id", "horizon_ms",
                                              "windows", *METRICS])
    averages = {col: (col, "mean") for col in METRICS}
    people = sessions.groupby(["variant", "participant_id", "horizon_ms"], as_index=False, sort=False).agg(
        windows=("windows", "sum"), sessions=("sequence_id", "size"), **averages)
    people_overall = people.groupby(["variant", "participant_id"], as_index=False, sort=False).agg(
        windows=("windows", "first"), sessions=("sessions", "first"), **averages)
    cohort = _cohort(people, ["variant", "horizon_ms"])
    overall = _cohort(people_overall, ["variant"])
    paired_people, paired_cohort = _paired(people, ["horizon_ms"])
    paired_people_overall, paired_overall = _paired(people_overall, [])
    vs_adapter = paired_overall.loc[paired_overall.reference.eq("hmd_adapter")].set_index("variant")
    overall["viewers_lower_score_vs_hmd_adapter"] = overall.variant.map(vs_adapter.viewers_lower_score).fillna(0).astype(int)
    support = pd.DataFrame([dict(eligible_windows=len(target), windows=matched, excluded_windows=len(target)-matched,
                                 input_excluded_windows=len(target)-n_input_valid,
                                 prediction_excluded_windows=n_input_valid-matched, sessions=int((counts > 0).sum()),
                                 participants=int(sessions.participant_id.nunique()))])
    return dict(overall=overall, cohort_horizon=cohort, participant_horizon=people,
                paired_cohort_horizon=paired_cohort, paired_participant_horizon=paired_people,
                paired_overall=paired_overall, paired_participant_overall=paired_people_overall, support=support)
