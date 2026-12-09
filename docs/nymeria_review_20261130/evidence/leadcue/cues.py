"""Motion cues and evaluation groups available from a single 25-tick pose history."""
from collections import defaultdict
import math

import numpy as np
import torch
from torch.nn import functional as F

from nymeria02.regional import body_features, rates


STRATA = ("body_first_head_quiet", "head_already_moving", "same_tick", "other")
SPEED_NAMES = ("head_mps", "head_radps", "chest_mps", "chest_radps",
               "hand_mps", "hand_radps", "foot_mps", "foot_radps")
STREAM_NAMES = ("head_translation", "head_rotation", "head_combined", "chest", "hands", "feet")
FEATURE_NAMES = tuple(
    f"{stream}_{stat}" for stream in STREAM_NAMES
    for stat in ("log_current", "log_mean_120ms", "onset_recency", "active")
)
# Floors prevent stationary-tracker jitter from setting the entire activity scale.
_SPEED_FLOORS = (.02, math.radians(3), .02, math.radians(3),
                 .04, math.radians(5), .04, math.radians(5))
_RECENT_TICKS = 5  # 200 ms from first high sample to decision
_LOW_RATIO = .6


def _head_rates(hmd):
    linear, angular = rates(hmd[..., :3], F.normalize(hmd[..., 3:], dim=-1))
    # The pose at tick zero has no preceding measurement within the history.
    return linear[:, 1:], angular[:, 1:]


def _region_speeds(body):
    upper, feet = body_features(body)
    upper = upper[:, 1:].reshape(body.shape[0], body.shape[1] - 1, 3, 15)
    feet = feet[:, 1:]
    speeds = []
    for points in (upper[:, :, :1], upper[:, :, 1:], feet):
        for components in (slice(9, 12), slice(12, 15)):
            speeds.append(points[..., components].norm(dim=-1).amax(dim=-1))
    return torch.stack(speeds, dim=-1)


@torch.no_grad()
def fit_thresholds(corpus, cfg):
    """Equal-participant TRAIN p75 of the final observed interval in each sampled window."""
    from nymeria02.training import _batches, _options
    cfg = _options(cfg)
    by_person = defaultdict(list)
    for batch in _batches(corpus, cfg, "expert_fit", "Calibrate observed motion on TRAIN"):
        h = torch.as_tensor(batch["hmd"], dtype=torch.float32)
        b = torch.as_tensor(batch["body"], dtype=torch.float32)
        lin, ang = _head_rates(h)
        head = torch.stack((lin[:, -1].norm(dim=-1), ang[:, -1].norm(dim=-1)), -1)
        speeds = torch.cat((head, _region_speeds(b)[:, -1]), dim=-1)
        by_person[batch["participant_id"]].append(speeds.cpu().numpy())
    samples = [np.concatenate(parts) for parts in by_person.values()]
    if not samples:
        raise ValueError("Training histories are required to calibrate motion thresholds.")
    speeds = np.concatenate(samples)
    if not np.isfinite(speeds).all():
        raise ValueError("Nonfinite TRAIN motion cue encountered during threshold calibration.")
    weights = np.concatenate([np.full(len(a), 1. / len(a)) for a in samples])
    high = {}
    for i, name in enumerate(SPEED_NAMES):
        order = np.argsort(speeds[:, i], kind="stable")
        j = np.searchsorted(np.cumsum(weights[order]), .75 * weights.sum())
        high[name] = max(float(speeds[order[j], i]), _SPEED_FLOORS[i])
    return {"version": 1, "fit_role": "expert_fit", "quantile": .75, "high": high,
            "low_to_high_ratio": _LOW_RATIO, "confirmation_ticks": 2,
            "recent_ticks": _RECENT_TICKS, "sample_hz": 25,
            "n_participants": len(samples), "n_windows": len(speeds)}


def _streams(hmd, body, thresholds, body_enabled):
    lin, ang = _head_rates(hmd)
    high = thresholds["high"]
    pos = lin.norm(dim=-1) / high["head_mps"]
    rot = ang.norm(dim=-1) / high["head_radps"]
    if body_enabled:
        raw = _region_speeds(body)
        scales = raw.new_tensor([high[name] for name in SPEED_NAMES[2:]])
        regions = (raw / scales).unflatten(-1, (3, 2)).amax(dim=-1)
    else:
        # The matched model gets three measured HMD-axis cues in the regional slots.
        # There is no access to the tracker tensor in this branch.
        regions = torch.maximum(lin.abs() / high["head_mps"], ang.abs() / high["head_radps"])
    return torch.cat((pos[..., None], rot[..., None], torch.maximum(pos, rot)[..., None], regions), -1)


def _history_state(x):
    """Most recent confirmed onset and hysteretic activity state at each observed interval."""
    high, low = x >= 1., x <= _LOW_RATIO
    tick = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    # Each state change needs two observations. A crossing is timestamped at the
    # first high interval, and becomes knowable only at the second high interval.
    pair_high = F.pad(high[:, :-1] & high[:, 1:], (0, 0, 1, 0), value=False)
    pair_low = F.pad(low[:, :-1] & low[:, 1:], (0, 0, 1, 0), value=False)
    last_high = torch.where(pair_high, tick, -1).cummax(dim=1).values
    last_low = torch.where(pair_low, tick, -1).cummax(dim=1).values
    previous_high = F.pad(last_high[:, :-1], (0, 0, 1, 0), value=-1)
    # If motion was already active at the left edge its onset is unknown.
    onset = pair_high & (last_low > previous_high)
    latest = torch.where(onset, tick - 1, -1).amax(dim=1)
    return latest, last_high > last_low


def cue_features(h, b, thresholds, body_enabled: bool):
    """Return 24 causal features in stream-major order. No onset is encoded as zero recency."""
    streams = _streams(h, b, thresholds, body_enabled)
    latest, active = _history_state(streams)
    length = streams.shape[1]
    recency = (latest + 1).to(streams.dtype) / length
    values = (torch.log1p(streams[:, -1]), torch.log1p(streams[:, -3:].mean(dim=1)),
              recency, active[:, -1].to(streams.dtype))
    return torch.stack(values, dim=-1).flatten(1)


@torch.no_grad()
def classify_windows(h, b, thresholds):
    """Classify observable situations at t; head movement after t never enters these labels."""
    streams = _streams(h, b, thresholds, body_enabled=True)
    head = streams[..., 2]
    # A second limb starting while another is moving does not reset whole-body onset.
    body = streams[..., 3:].amax(dim=-1)
    latest, active = _history_state(torch.stack((head, body), dim=-1))
    head_start, body_start = latest.unbind(-1)
    ticks = torch.arange(head.shape[1], device=head.device)
    recent_body = (body_start >= 0) & (ticks[-1] - body_start <= _RECENT_TICKS)
    # Require quiet head from two intervals before body onset through the decision.
    around = ticks[None, :] >= body_start[:, None] - 2
    quiet_head = ((head <= _LOW_RATIO) | ~around).all(dim=1)
    before = (body_start - 1).clamp_min(0)
    head_active_before = active[..., 0].gather(1, before[:, None]).squeeze(1)
    # A one-tick lead is also observable when the second high head tick coincides
    # with the first high body tick, i.e. the physical rises were 40 ms apart.
    head_active_before |= (head_start == body_start - 1) & (head_start >= 0)
    labels = torch.full_like(body_start, STRATA.index("other"))
    labels[recent_body & quiet_head] = STRATA.index("body_first_head_quiet")
    labels[recent_body & head_active_before] = STRATA.index("head_already_moving")
    labels[recent_body & (head_start == body_start)] = STRATA.index("same_tick")
    return [STRATA[i] for i in labels.cpu().tolist()]
