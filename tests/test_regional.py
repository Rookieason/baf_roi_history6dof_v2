import numpy as np
from scipy.spatial.transform import Rotation

from baf_roi_joint.regional import correct, regional_features, residual
from baf_roi_joint.regional_eval import errors, weights


def poses():
    rng = np.random.default_rng(5)
    p = rng.normal(size=(8, 25, 6, 3))
    q = Rotation.random(8*25*6, random_state=rng).as_quat().reshape(8, 25, 6, 4)
    a = np.concatenate([p, q], -1)
    return a[:, :, 0], a[:, :, 1:]


def test_regions_and_sign():
    h, b = poses()
    x = regional_features(h, b)
    assert x.shape == (8, 135)
    b[:, ::2, :, 3:] *= -1
    h[:, 1::2, 3:] *= -1
    np.testing.assert_allclose(x, regional_features(h[:, -5:], b[:, -5:]), atol=1e-10)
    b[:, -1, 1, 0] += 1
    changed = regional_features(h, b) != x
    assert changed[:, 27:87].any()
    np.testing.assert_allclose(x[:, :27], regional_features(h, b)[:, :27], atol=1e-10)
    np.testing.assert_allclose(x[:, 87:], regional_features(h, b)[:, 87:], atol=1e-10)


def test_lags_and_frames():
    h = np.zeros((1, 5, 7))
    h[..., -1] = 1
    b = np.repeat(h[:, :, None], 5, axis=2)
    b[:, -1, :3, 0] = .04
    x = regional_features(h, b)
    np.testing.assert_allclose(x[0, [27, 33, 39]], [1, .5, .25])
    np.testing.assert_allclose(x[:, 45:], 0)  # hands move with the chest


def test_left_rotation_and_scoring():
    h, _ = poses()
    target, base = h[:, :5], h[:, -5:]
    y = residual(target, base)
    np.testing.assert_allclose(residual(target, correct(base, y)), 0, atol=1e-12)
    actual = residual(target, correct(base, .3*y))
    e = errors(y, .3*y)
    np.testing.assert_allclose(e[..., 0], 1000*np.linalg.norm(actual[..., :3], axis=-1))
    np.testing.assert_allclose(e[..., 1], np.degrees(np.linalg.norm(actual[..., 3:], axis=-1)))


def test_recording_balance():
    np.testing.assert_allclose(weights('aaab', '1123'), [.125, .125, .25, .5])


def test_ridge_round_trip_and_horizon_guard():
    from baf_roi_joint.regional import refine_forecast
    from baf_roi_joint.regional_eval import fit
    h, b = poses()
    x = regional_features(h, b)
    base = h[:, -5:]
    delta = np.zeros((len(h), 5, 6))
    delta[..., 0] = .01
    target = correct(base, delta)
    rows = (np.arange(len(h)), np.arange(len(h)), x, x, base, base, target)
    model, penalties = fit(rows, rows, np.arange(135))
    assert penalties[0] is not None
    hs = [40, 80, 120, 160, 200]
    model['horizons_ms'] = np.array(hs)
    np.testing.assert_allclose(refine_forecast(h, b, base, hs, model), target, atol=1e-10)
    with np.testing.assert_raises(ValueError):
        refine_forecast(h, b, base, hs[::-1], model)


def test_continuous_forecast_has_no_future_inputs():
    from baf_roi_joint.continuous_cache import forecast, windows
    from baf_roi.pose import ypr_to_quat
    from baf_roi.data import Series
    from baf_roi_joint.prepare import anchored_head
    from baf_roi.pose import quat_to_ypr

    h, b = poses()
    h, b = h.reshape(-1, 7), b.reshape(-1, 5, 7)
    a = dict(hmd_position_m=h[:, :3], hmd_quat_xyzw=h[:, 3:], hmd_valid=np.ones(len(h), bool),
             target_hmd_position_m=h[:, :3].copy(), target_hmd_quat_xyzw=h[:, 3:].copy(),
             target_valid=np.ones(len(h), bool), body_position_m=b[..., :3],
             body_quat_xyzw=b[..., 3:], body_valid=np.ones(b.shape[:2], bool))
    joints = list(range(5))
    origins = windows(a, joints, 5)[:2]

    class LastPose:
        def forecast_batch(self, history, hs):
            for row, t in zip(history, origins):
                clip = h[t-25:t+1]
                yaw = quat_to_ypr(clip[0, [6, 3, 4, 5]])[0]
                truth = anchored_head(clip[:, :3], clip[:, 3:], clip[0, :3], yaw)
                np.testing.assert_allclose(row, Series(np.arange(26)/25, truth).history(25),
                                           atol=1e-9)
            last = np.repeat(history[:, -1:], 7, axis=1)
            return dict(rollout_positions_m=last[..., :3],
                        rollout_quaternions_wxyz=ypr_to_quat(last[..., 3:]))

    before = forecast(a, origins, joints, LastPose())
    np.testing.assert_allclose(before[2][..., :3], 0, atol=1e-9)
    a['target_hmd_position_m'] += 8
    h[origins[-1]+1:] = 0
    b[origins[-1]+1:] = 0
    after = forecast(a, origins, joints, LastPose())
    for x, y in zip(before[:3], after[:3]):
        np.testing.assert_array_equal(x, y)
    assert not np.allclose(before[3], after[3])
