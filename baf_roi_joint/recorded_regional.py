"""Evaluate regional correction with 20261031 sensor.full v2 poses, without CSI."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from baf_roi.data import Series
from baf_roi.pose import ypr_to_quat
from baf_roi.runtime import Predictor
from baf_roi_joint.common import OUTPUT_ROOT, sha256, write_json
from baf_roi_joint.regional import inverse, product, rotate
from baf_roi_joint.regional_eval import collect, evaluate


HORIZONS = list(range(50, 1001, 50))


def decode(p, ids):
    h = p['hmd']
    if (p['version'] != 2 or p['capture_rate_hz'] != 30 or not h['canonical_available']
            or not h['base']['pose_available'] or h['coordinate_convention'] !=
            'unreal_world_cm_x_forward_y_right_z_up_pitch_positive_up'):
        raise ValueError('Invalid canonical HMD')
    head = np.r_[np.asarray(h['position_cm']) / 100, h['yaw_deg'], h['pitch_deg'], h['roll_deg']]
    trackers = {item['tracker_number']: item for item in p['trackers']}
    selected = [trackers[i] for i in ids]
    hands = [p['controller_' + side] for side in ('left', 'right')]
    if not (all(t['tracked'] and t['pose_available'] for t in selected)
            and all(c['grip_tracked'] and c['grip_pose_available'] for c in hands)):
        return head, None
    poses = [t['world_pose'] for t in selected]
    poses[1:1] = [c['grip_world_pose'] for c in hands]
    body = np.array([item['position_cm'] + item['quaternion_xyzw'] for item in poses], float)
    body[:, :3] /= 100
    if not np.isfinite(body).all() or (abs(np.linalg.norm(body[:, 3:], axis=1)-1) > .02).any():
        return head, None
    return head, body


def session(path, ids, model):
    offsets = np.asarray(HORIZONS) / 1000
    lookahead = offsets[-1]
    rows = []
    for file in sorted(path.glob('*.csv')):
        with file.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                rows.append((float(row['recv_unix']), *decode(json.loads(row['payload_json']), ids)))
    if not rows:
        raise ValueError(f'No recordings under {path}')
    times = np.array([r[0] for r in rows])
    times -= times[0]
    if (np.diff(times) <= 0).any():
        raise ValueError(f'Non-increasing receive clock in {path}')
    head = np.stack([r[1] for r in rows])
    valid = np.array([r[2] is not None for r in rows])
    body = np.stack([r[2] if r[2] is not None else np.zeros((5, 7)) for r in rows])
    batches = []
    for ix in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(times) > .1)+1):
        t = times[ix]
        if t[-1]-t[0] < 29/30 + lookahead:
            continue
        series = Series(t, head[ix], .1)
        # Each decision is an actual packet. Body validity after it cannot select origins.
        origins = [i for i in range(len(t)) if t[i]-t[0] >= 29/30 and t[-1]-t[i] >= lookahead
                   and valid[ix[np.searchsorted(t, t[i]-.16, side='right')-1:i+1]].all()]
        if not origins:
            continue
        anchor = t[origins, None]
        query = anchor + np.arange(-4, 1)*.04
        obs = np.stack([series.at(q, cutoff_index=i) for q, i in zip(query, origins)])
        future = np.stack([series.at(a + offsets) for a in anchor])
        h = np.concatenate((obs[..., :3], ypr_to_quat(obs[..., 3:])[..., [1, 2, 3, 0]]), -1)
        region = np.empty((*query.shape, 5, 7))
        for j in range(5):
            samples = body[ix, j].copy()
            samples[~valid[ix], 3:] = [0, 0, 0, 1]
            for k in range(3):
                region[:, :, j, k] = np.interp(query, t, samples[:, k])
            interp = Slerp(t, Rotation.from_quat(samples[:, 3:]))
            region[:, :, j, 3:] = interp(query.ravel()).as_quat().reshape(*query.shape, 4)
        hist = np.stack([series.history(i) for i in origins])
        outputs = [model.forecast_batch(hist[i:i+256], HORIZONS) for i in range(0, len(hist), 256)]
        pos = np.concatenate([o['positions_m'] for o in outputs])
        quat = np.concatenate([o['quaternions_wxyz'] for o in outputs])

        def local(xyz, wxyz):
            ref = inverse(h[:, -1:, 3:])
            return np.concatenate((rotate(ref, xyz-h[:, -1:, :3]),
                                   product(ref, wxyz[..., [1, 2, 3, 0]])), -1)

        batches.append((h, region, local(pos, quat), local(future[..., :3], ypr_to_quat(future[..., 3:]))))
    if not batches:
        raise ValueError(f'No usable windows in {path}')
    return dict(zip(('head', 'body', 'base', 'target'), map(np.concatenate, zip(*batches))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trackers', nargs=3, type=int, required=True, metavar=('TORSO','LEFT_FOOT','RIGHT_FOOT'))
    parser.add_argument('--run', type=Path, default=OUTPUT_ROOT/'tonic_nstc_csi_20261031/run_20261124T111647Z')
    args = parser.parse_args()
    if len(set(args.trackers)) != 3:
        parser.error('Choose three distinct tracker IDs')
    folder = args.run/'models/baf_roi'
    checkpoint = folder/'baf_roi.pt'
    split = json.loads((folder/'data_manifest.json').read_text())['split']
    config = json.loads((args.run/'resolved_input_config.json').read_text())
    if split != json.loads(Path(config['split']['manifest']).read_text()):
        raise ValueError('Recorded split differs from checkpoint')
    db = Path(config['data']['dataset_root'])/'db'
    torch.set_num_threads(2)
    model = Predictor.load(checkpoint, 'cpu')
    out = Path(mkdtemp(prefix='regional_20261031_', dir=OUTPUT_ROOT))
    print(out, flush=True)
    records = []
    for role, names in split.items():
        for name in names:
            data = session(db/name/'sensor.full.50010', args.trackers, model)
            print(role, name, len(data['head']), flush=True)
            # Participant identity is unknown. Give equal weight to each session.
            records.append(dict(viewer=name, session=name, split='val' if role == 'valid' else role, **data))
    write_json(out/'protocol.json', dict(split=split, horizons_ms=HORIZONS, trackers=args.trackers, checkpoint=checkpoint,
                                        digest=sha256(checkpoint), weighting='equal sessions',
                                        windows={r['session']: len(r['head']) for r in records}))
    evaluate(collect(records), HORIZONS, out)
    result = json.loads((out/'results.json').read_text())['models']
    with (out/'by_horizon.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'horizon_ms', 'translation_mm', 'rotation_deg'])
        for name, metrics in result.items():
            for ms, pair in zip(HORIZONS, metrics['horizons'], strict=True):
                writer.writerow([name, ms, *pair])
    head, full = (np.array(result[k]['mean']) for k in ('head', 'full'))
    print('Body improvement vs head-only (translation %, rotation %)', 100*(head-full)/head)
    print(out/'results.json')


if __name__ == '__main__':
    main()
