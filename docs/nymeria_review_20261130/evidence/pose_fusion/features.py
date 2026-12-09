"""Regional kinematics and past-only head/body correlations from native 25 Hz poses.

No shared horizontal heading between the two tracking worlds is required. Local
vectors stay in the relevant anatomy frame. Only motion magnitudes and projections
onto each world's physical vertical enter the cross-stream correlations.
"""
import numpy as np

from yaw_probe.geometry import _inverse, _multiply, _twist, _up, wrap_deg


HZ = 25
LAGS_MS = (0, 40, 80, 120)
CORRELATION_INTERVALS = 12
BLOCK_WIDTHS = {"head": 27, "upper": 60, "lower": 48, "upper_corr": 32, "lower_corr": 32}


def _pose_parts(pose):
    p, q = np.asarray(pose[..., :3], dtype=np.float64), np.asarray(pose[..., 3:], dtype=np.float64)
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(p).all() or not np.isfinite(length).all() or np.any(abs(length - 1.) > .02):
        raise ValueError("Supply valid positions in metres and unit XYZW quaternions for the requested trackers.")
    return p, q / length


def _rotate(q, vector):
    cross = 2. * np.cross(q[..., :3], vector)
    return vector + q[..., 3:] * cross + np.cross(q[..., :3], cross)


def _rotvec(q):
    """Shortest rotation vector, including a sign-invariant tie break at a half-turn."""
    v, w = q[..., :3], q[..., 3:]
    axis = np.take_along_axis(v, np.argmax(np.abs(v), axis=-1, keepdims=True), axis=-1)
    sign = np.where(np.where(w != 0., w, axis) < 0., -1., 1.)
    v = v * sign
    sine = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2. * np.arctan2(sine, abs(w))
    scale = np.divide(angle, sine, out=np.full_like(sine, 2.), where=sine > 1e-12)
    return v * scale


def _kinematics(p, q, frame_inverse=None):
    """Recent mean displacement and rotation rates in one fixed anatomical basis."""
    cols = []
    for n in (1, 2, 4):
        dp = p[:, -1] - p[:, -1 - n]
        dr = _rotvec(_multiply(q[:, -1], _inverse(q[:, -1 - n])))
        if frame_inverse is not None:
            dp, dr = _rotate(frame_inverse, dp), _rotate(frame_inverse, dr)
        cols.append(np.concatenate((dp, dr), axis=-1).reshape(len(p), -1) * (HZ / n))
    return np.concatenate(cols, axis=1)


def _turn(q, up, start, end=-1):
    dq = _multiply(q[:, end], _inverse(q[:, start]))
    radians = np.deg2rad(_twist(dq, up))
    # The vertical twist is undefined for an exactly horizontal half-turn. The
    # finite vertical component of its shortest rotation vector is zero there.
    return np.where(np.isfinite(radians), radians, _rotvec(dq) @ up)


def _region_turns(q, up, head_turns):
    """Signed regional turn and shared turn amplitude when head/region agree or oppose."""
    columns = []
    for n in (2, 4):
        region = _turn(q, up, -1 - n)
        h = head_turns[n]
        shared = np.sign(region) * np.minimum(abs(region), abs(h))
        direction = region * h
        columns.extend((region, np.where(direction > 0., shared, 0.), np.where(direction < 0., shared, 0.)))
    return np.concatenate(columns, axis=1)


def _motion_traces(p, q, up):
    """[batch, interval, sensor, 4] signed vertical speed, horizontal speed, spin and angular speed."""
    v = np.diff(p, axis=1) * HZ
    w = _rotvec(_multiply(q[:, 1:], _inverse(q[:, :-1]))) * HZ
    vertical = v @ up
    horizontal = np.linalg.norm(v - vertical[..., None] * up, axis=-1)
    return np.stack((vertical, horizontal, w @ up, np.linalg.norm(w, axis=-1)), axis=-1)


def _lagged_corr(head, region):
    """Each positive lag pairs earlier body motion with later, already-observed HMD motion."""
    n = CORRELATION_INTERVALS
    hx = head[:, -n:]
    hx = hx - hx.mean(axis=1, keepdims=True)
    hs = np.linalg.norm(hx, axis=1)
    cols = []
    for lag_ms in LAGS_MS:
        end = region.shape[1] - lag_ms // 40
        bx = region[:, end-n:end]
        bx = bx - bx.mean(axis=1, keepdims=True)
        bs = np.linalg.norm(bx, axis=1)
        usable = (hs > 1e-6 * np.sqrt(n)) & (bs > 1e-6 * np.sqrt(n))
        cross = np.sum(hx * bx, axis=1)
        r = np.divide(cross, hs * bs, out=np.zeros_like(cross), where=usable)
        cols.append(np.clip(r, -1., 1.).reshape(len(head), -1))
    return np.concatenate(cols, axis=1)


def motion_features(head, body, head_up=(0, 0, 1), body_up=(0, 0, 1), *, include=None):
    """Extract finite float64 feature blocks from native 25-tick world_from_tracker poses.

    head is [B,25,7]. body, when used, is [B,25,5,7] in chest, left/right
    hand, left/right foot order. With body=None, the default returns only head.
    Optional include selects exactly the named blocks. Unused tracker slots
    can be missing and are never validated or encoded.
    """
    wanted = set(BLOCK_WIDTHS if body is not None else ("head",)) if include is None else set(include)
    head = np.asarray(head)
    if head.ndim != 3 or head.shape[1:] != (25, 7) or not wanted or wanted.difference(BLOCK_WIDTHS):
        raise ValueError("Supply [B,25,7] head histories and a nonempty set of supported feature blocks.")
    n = len(head)
    if wanted - {"head"} and np.shape(body) != (n, 25, 5, 7):
        raise ValueError("The requested body blocks require aligned [B,25,5,7] tracker poses.")
    if n == 0:
        return {name: np.empty((0, width)) for name, width in BLOCK_WIDTHS.items() if name in wanted}
    hp, hq = _pose_parts(head[:, :, None, :])
    hu = _up(head_up)
    head_turns = {k: _turn(hq, hu, -1-k) for k in (1, 2, 4)}
    result = {}
    if "head" in wanted:
        head_basis = _inverse(hq[:, -1])
        prior = _turn(hq, hu, -5, -3)
        recent = head_turns[2]
        change = np.deg2rad(wrap_deg(np.rad2deg(recent - prior)))
        turns = (head_turns[1], recent, head_turns[4], prior, change, recent * abs(recent))
        gravity = _rotate(head_basis[:, 0], hu)
        result["head"] = np.column_stack((_kinematics(hp, hq, head_basis), *turns, gravity))
    if wanted <= {"head"}:
        return result
    body = np.asarray(body)
    bu = _up(body_up)
    if {"upper_corr", "lower_corr"} & wanted:
        head_trace = _motion_traces(hp, hq, hu)
    if {"upper", "upper_corr"} & wanted:
        p, q = _pose_parts(body[:, :, :3])
        if "upper" in wanted:
            chest, chest_q = p[:, :, :1], q[:, :, :1]
            inv = _inverse(chest_q)
            # Hands are measured in the moving chest frame. A rigid upper-body
            # turn creates chest motion and zero hand-articulation motion.
            hands = _rotate(inv, p[:, :, 1:] - chest)
            hands_q = _multiply(inv, q[:, :, 1:])
            torso = _kinematics(chest, chest_q, inv[:, -1])
            result["upper"] = np.column_stack((torso, _kinematics(hands, hands_q),
                                               _region_turns(chest_q, bu, head_turns)))
        if "upper_corr" in wanted:
            trace = _motion_traces(p, q, bu)
            upper_trace = np.concatenate((trace[:, :, :1], trace[:, :, 1:].mean(axis=2, keepdims=True)), axis=2)
            result["upper_corr"] = _lagged_corr(head_trace, upper_trace)
    if {"lower", "lower_corr"} & wanted:
        p, q = _pose_parts(body[:, :, 3:])
        if "lower" in wanted:
            # Both feet use a common left-foot decision basis while retaining laterality.
            result["lower"] = np.column_stack((_kinematics(p, q, _inverse(q[:, -1, :1])),
                                               _region_turns(q, bu, head_turns)))
        if "lower_corr" in wanted:
            result["lower_corr"] = _lagged_corr(head_trace, _motion_traces(p, q, bu))
    return result
