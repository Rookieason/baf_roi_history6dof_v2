"""Causal motion features and direct pose corrections. All internal quaternions are XYZW."""
import numpy as np
from scipy.spatial.transform import Rotation


def inverse(q):
    return q * [-1, -1, -1, 1]


def product(a, b):
    u, v = a[..., :3], b[..., :3]
    return np.concatenate((np.cross(u, v) + a[..., 3:] * v + b[..., 3:] * u,
                           a[..., 3:] * b[..., 3:] - (u*v).sum(-1, keepdims=True)), -1)


def rotate(q, v):
    axis = q[..., :3]
    return v + 2 * np.cross(axis, np.cross(axis, v) + q[..., 3:] * v)


def log_rotation(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(*q.shape[:-1], 3)


def exp_rotation(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_quat().reshape(*v.shape[:-1], 4)


def unpack(pose):
    pose = np.asarray(pose, dtype=float)
    norm = np.linalg.norm(pose[..., 3:], axis=-1, keepdims=True)
    if pose.shape[-1] != 7 or not np.isfinite(pose).all() or (abs(norm-1) > .02).any():
        raise ValueError('Expected finite XYZ and unit XYZW')
    return pose[..., :3], pose[..., 3:] / norm


def regional_features(head, body):
    """Observed [N,T,7] and [N,T,5,7] at 25 Hz. T8, left/right hands, left/right feet."""
    if head.ndim != 3 or head.shape[1] < 5 or body.shape != (*head.shape[:2], 5, 7):
        raise ValueError('Need five or more synchronized head and body samples')
    hp, hq = unpack(head[:, -5:, None])
    bp, bq = unpack(body[:, -5:])
    lags = np.array([1, 2, 4])

    def motion(p, q, basis=None):
        dp = p[:, -1:] - p[:, -1-lags]
        dr = log_rotation(product(q[:, -1:], inverse(q[:, -1-lags])))
        if basis is not None:
            dp, dr = rotate(basis, dp), rotate(basis, dr)
        rates = np.concatenate((dp, dr), -1) * (25 / lags)[None, :, None, None]
        return rates.reshape(len(p), -1)

    def wrap(a):
        return (a + np.pi) % (2*np.pi) - np.pi

    def turn(q, start, end=-1):
        dq = product(q[:, end], inverse(q[:, start]))
        z, w = dq[..., 2], dq[..., 3]
        angle = wrap(2*np.arctan2(z, w))
        singular = np.hypot(z, w) <= 1e-6
        if singular.any():
            angle[singular] = log_rotation(dq[singular])[:, 2]
        return angle

    turns = [turn(hq, -1-k) for k in lags]
    prior = turn(hq, -5, -3)
    local = inverse(hq[:, -1:])
    up = rotate(local[:, 0, 0], np.array([0., 0., 1.]))
    h = np.column_stack([motion(hp, hq, local), *turns, prior, wrap(turns[1]-prior),
                         turns[1]*abs(turns[1]), up])

    def agreement(q):
        cols = []
        for k, ht in zip(lags[1:], turns[1:]):
            bt = turn(q, -1-k)
            shared = np.sign(bt)*np.minimum(abs(bt), abs(ht))
            cols.extend([bt, shared*(bt*ht > 0), shared*(bt*ht < 0)])
        return np.column_stack(cols)

    chest = bq[:, :, :1]
    inv = inverse(chest)
    hands = rotate(inv, bp[:, :, 1:3] - bp[:, :, :1])
    upper = np.column_stack([motion(bp[:, :, :1], chest, inv[:, -1:]),
                             motion(hands, product(inv, bq[:, :, 1:3])), agreement(chest)])
    feet = bq[:, :, 3:]
    lower = np.column_stack([motion(bp[:, :, 3:], feet, inverse(feet[:, -1:, :1])),
                             agreement(feet)])
    return np.column_stack([h, upper, lower])


def residual(target, base):
    p, q = unpack(target)
    b, r = unpack(base)
    return np.concatenate((p-b, log_rotation(product(q, inverse(r)))), -1)


def correct(base, delta):
    p, q = unpack(base)
    return np.concatenate((p + delta[..., :3], product(exp_rotation(delta[..., 3:]), q)), -1)


def predict(x, base, model):
    """Apply a fitted regional_eval NPZ to forecasts in the decision head frame."""
    z = (x[:, model['cols']] - model['mu']) / model['scale']
    return correct(base, (z @ model['coef'] + model['bias']).reshape(*base.shape[:2], 6))


def refine_forecast(head, body, base, horizons_ms, model):
    """Correct local XYZ/XYZW poses using native-world observed histories only."""
    if (not np.array_equal(model['horizons_ms'], horizons_ms)
            or base.shape != (len(head), len(horizons_ms), 7)):
        raise ValueError('Forecast horizons or shape do not match this regional model')
    return predict(regional_features(head, body), base, model)
