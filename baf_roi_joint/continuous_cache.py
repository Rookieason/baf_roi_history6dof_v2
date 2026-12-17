"""Run our frozen autoregressive BAF on regularly spaced NymeriaPlus decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baf_roi.pose import interpolate_predictions, quat_to_ypr, ypr_to_quat
from baf_roi.runtime import Predictor
from baf_roi_joint.common import load_segment, output_path, sequences, sha256
from baf_roi_joint.regional import inverse, product, rotate


def windows(a, joints, stride):
    if stride < 1:
        raise ValueError('Stride must be positive')
    valid = a['hmd_valid']
    obs = np.arange(25, len(valid)-5, stride)
    past = obs[:, None] + np.arange(-25, 1)
    future = obs[:, None] + np.arange(1, 6)
    keep = (valid[past].all(1) & a['target_valid'][future].all(1)
            & a['body_valid'][past[:, -5:]][:, :, joints].all((1, 2)))
    return obs[keep]


def forecast(a, t, joints, model):
    head = np.concatenate([a['hmd_position_m'], a['hmd_quat_xyzw']], -1).astype(float)
    idx = t[:, None] + np.arange(-25, 1)
    # Recenter each observed window at its first sample like a short BAF clip.
    h = head[idx]
    yaw = quat_to_ypr(h[:, 0, [6, 3, 4, 5]])[:, 0]
    q = ypr_to_quat(np.stack([-yaw, yaw*0, yaw*0], -1))[:, None, [1, 2, 3, 0]]
    pos = rotate(q, h[..., :3]-h[:, :1, :3]) + [0., 0., 1.6]
    angles = quat_to_ypr(product(q, h[..., 3:])[..., [3, 0, 1, 2]])
    # Vectorized Series.history at 30 Hz on the contiguous observed 25 Hz grid.
    timestamps = 25 - np.arange(29, -1, -1)*25/30
    lo, hi = np.floor(timestamps).astype(int), np.ceil(timestamps).astype(int)
    w = (timestamps-lo)[None, :, None]
    unwrapped = np.unwrap(angles, axis=1, period=360)
    xyz = pos[:, lo]*(1-w) + pos[:, hi]*w
    ypr = (unwrapped[:, lo]*(1-w) + unwrapped[:, hi]*w + 180) % 360 - 180
    result = model.forecast_batch(np.concatenate([xyz, ypr], -1), [200])
    # Reuse the same six-step rollout for the native 25 Hz horizons.
    p, r = interpolate_predictions(result['rollout_positions_m'], result['rollout_quaternions_wxyz'],
                                   [40, 80, 120, 160, 200])
    local = inverse(product(q, h[:, -1:, 3:]))
    base = np.concatenate([rotate(local, p-pos[:, -1:]), product(local, r[..., [1, 2, 3, 0]])], -1)
    future = t[:, None] + np.arange(1, 6)
    ref = inverse(h[:, -1:, 3:])
    target = np.concatenate([rotate(ref, a['target_hmd_position_m'][future]-h[:, -1:, :3]),
                             product(ref, a['target_hmd_quat_xyzw'][future])], -1)
    body = np.concatenate([a[k][idx[:, -5:]][:, :, joints]
                           for k in ('body_position_m', 'body_quat_xyzw')], -1)
    return h[:, -5:], body, base, target


def export(run, destination, stride):
    torch.set_num_threads(2)
    manifest = json.loads((run/'dataset/frozen_manifest.json').read_text())
    root, doc = sequences(manifest['source_root'])
    checkpoint = run/'models/baf/baf_roi.pt'
    if sha256(checkpoint) != manifest['baseline_sha256'] or doc['fingerprint'] != manifest['source_fingerprint']:
        raise ValueError('Changed checkpoint or release')
    model = Predictor.load(checkpoint, 'cuda' if torch.cuda.is_available() else 'cpu')
    joints = [doc['body_segment_names'].index(n) for n in ('T8','L_Hand','R_Hand','L_Foot','R_Foot')]
    destination.mkdir(parents=True, exist_ok=False)
    for i, seq in enumerate(doc['sequences'].values()):
        batches = []
        for seg in seq['segments']:
            a = load_segment(root, seg)
            obs = windows(a, joints, stride)
            for start in range(0, len(obs), 512):
                batches.append(forecast(a, obs[start:start+512], joints, model))
        if batches:
            print(i, seq['split'], sum(len(b[0]) for b in batches), flush=True)
            np.savez(destination/f'{i}.npz', viewer=seq['participant_id'], session=seq['sequence_id'],
                     split=seq['split'], **dict(zip(('head','body','base','target'),
                                                   map(np.concatenate, zip(*batches)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('destination', type=output_path)
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    export(args.run, args.destination, args.stride)
