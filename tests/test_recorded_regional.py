import csv
import json

import numpy as np

from baf_roi.pose import ypr_to_quat
from baf_roi_joint.recorded_regional import session


def test_recorded_horizons_require_continuous_future(tmp_path):
    pose = dict(position_cm=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1])
    hand = dict(grip_tracked=True, grip_pose_available=True, grip_world_pose=pose)
    trackers = [dict(tracker_number=i, tracked=True, pose_available=True, world_pose=pose)
                for i in (2, 4, 5)]
    hmd = dict(canonical_available=True, base=dict(pose_available=True),
               coordinate_convention='unreal_world_cm_x_forward_y_right_z_up_pitch_positive_up',
               yaw_deg=0, pitch_deg=0, roll_deg=0)
    packet = dict(version=2, capture_rate_hz=30, hmd=hmd, trackers=trackers,
                  controller_left=hand, controller_right=hand)
    with (tmp_path/'example.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['recv_unix', 'payload_json'])
        # First segment has enough time for 200 ms, but not one full second.
        for t in np.r_[np.arange(25)/16, 3+np.arange(33)/16]:
            hmd['position_cm'] = [100*t, 0, 0]
            writer.writerow([t, json.dumps(packet)])

    class Static:
        def forecast_batch(self, history, horizons):
            assert horizons == list(range(50, 1001, 50))
            last = np.repeat(history[:, -1:], len(horizons), axis=1)
            return dict(positions_m=last[..., :3], quaternions_wxyz=ypr_to_quat(last[..., 3:]))

    data = session(tmp_path, [2, 4, 5], Static())
    assert data['target'].shape == data['base'].shape == (1, 20, 7)
    assert data['head'].shape == (1, 5, 7)
    np.testing.assert_allclose(data['target'][0, :, 0], np.arange(1, 21)/20)
    np.testing.assert_allclose(data['base'][0, :, :3], 0)
