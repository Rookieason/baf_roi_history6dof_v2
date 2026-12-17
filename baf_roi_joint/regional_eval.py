"""Matched pose ablations on continuous recordings or our frozen BAF event experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from baf_roi_joint.common import output_path, sha256, write_json
from baf_roi_joint.regional import (regional_features, residual, predict, rotate, inverse,
                                    product, exp_rotation)


def event_records(root):
    from baf_roi.pose import ypr_to_quat

    dataset = root / 'dataset'
    manifest = json.loads((dataset / 'frozen_manifest.json').read_text())
    names = json.loads((Path(manifest['source_root']) / 'dataset.json').read_text())['body_segment_names']
    joints = [names.index(n) for n in ('T8', 'L_Hand', 'R_Hand', 'L_Foot', 'R_Foot')]
    for row in manifest['records']:
        key = row['key']
        raw, frozen = [dataset / sub / (key + '.npz') for sub in ('segments', 'frozen')]
        if sha256(raw) != row['segment_sha256'] or sha256(frozen) != manifest['frozen_sha256'][key]:
            raise ValueError('Event inputs changed')
        with np.load(raw) as a, np.load(frozen) as f:
            t = a['origin_indices']
            np.testing.assert_array_equal(t, f['origin_indices'])
            idx = t[:, None] + np.arange(-4, 1)
            if t.min() < 4 or not a['body_valid'][idx][:, :, joints].all():
                raise ValueError('Incomplete regional input')
            for name in ('hmd', 'body'):
                if (a[name+'_source_end_timecode_ns'][idx] > a['timecode_ns'][idx]).any():
                    raise ValueError('Future donor')
            head = np.concatenate([a['hmd_position_m'][idx], a['hmd_quat_xyzw'][idx]], -1)
            body = np.concatenate([a['body_position_m'][idx][:, :, joints],
                                   a['body_quat_xyzw'][idx][:, :, joints]], -1)
            # Frozen predictions are in the clip frame with scalar-first quaternions.
            anchor = a['pose'][t, None]
            local = inverse(ypr_to_quat(anchor[..., 3:])[..., [1, 2, 3, 0]])

            def convert(prefix):
                p = rotate(local, f[prefix+'_p'] - anchor[..., :3])
                q = product(local, f[prefix+'_q'][..., [1, 2, 3, 0]])
                return np.concatenate([p, q], -1)

            yield dict(viewer=row['participant_id'], session=row['session'], head=head, body=body,
                       split='val' if row['split'] == 'valid' else row['split'],
                       target=convert('target'), base=convert('base'))


def continuous_records(root):
    for path in sorted(root.glob('*.npz')):
        with np.load(path) as f:
            yield dict(f)


def collect(records):
    splits = {}
    owners = {}
    rng = np.random.default_rng(42)
    for rec in records:
        role, viewer = str(rec['split']), str(rec['viewer'])
        if owners.setdefault(viewer, role) != role:
            raise ValueError('Viewer crosses splits')
        data = splits.setdefault(role, [])
        h, b = rec['head'], rec['body']
        x = regional_features(h, b)
        if role == 'train':
            shuffled = regional_features(h, b[rng.permutation(len(b))])
        else:
            shuffled = x
        data.append((np.full(len(h), viewer), np.full(len(h), str(rec['session'])), x, shuffled,
                     rec['base'], rec.get('refined', rec['base']), rec['target']))
    return {k: tuple(map(np.concatenate, zip(*v))) for k, v in splits.items()}


def weights(viewers, sessions):
    pairs = list(zip(viewers, sessions))
    counts = Counter(pairs)
    n = Counter(v for v, s in counts)
    return np.array([1/(len(n)*n[v]*counts[v, s]) for v, s in pairs])


def errors(y, delta):
    # Left corrections cancel the base in the relative rotation.
    mm = np.linalg.norm(y[..., :3] - delta[..., :3], axis=-1)*1000
    dq = product(exp_rotation(y[..., 3:]), inverse(exp_rotation(delta[..., 3:])))
    deg = np.degrees(2*np.arctan2(np.linalg.norm(dq[..., :3], axis=-1), abs(dq[..., 3])))
    return np.stack([mm, deg], -1)


def average(values, w):
    return np.einsum('n,nhd->hd', w, values)


def fit(train, val, cols, shuffled=False):
    v, s, x, noise, _, base, truth = train
    x = (noise if shuffled else x)[:, cols]
    w = weights(v, s)
    y = residual(truth, base).reshape(len(x), -1)
    mu, bias = w @ x, w @ y
    scale = np.sqrt(w @ ((x-mu)**2))
    scale[scale < 1e-8] = 1
    z = (x-mu)/scale
    gram = z.T @ (w[:, None]*z)
    cross = z.T @ (w[:, None]*(y-bias))
    vv, vs, vx, _, _, vb, vt = val
    vy, vw = residual(vt, vb), weights(vv, vs)
    vz = (vx[:, cols]-mu)/scale
    penalties = [None, 1., .1, .01]
    models, scores = [], []
    for alpha in penalties:
        coef = np.zeros_like(cross) if alpha is None else np.linalg.solve(
            gram + alpha*np.eye(len(mu)), cross)
        intercept = np.zeros_like(bias) if alpha is None else bias
        models.append((coef, intercept))
        delta = (vz @ coef + intercept).reshape(vy.shape)
        scores.append(average(errors(vy, delta), vw).mean(0))
    # Separate translation and rotation penalties, shared across horizons.
    choices = np.argmin(scores, axis=0)
    coef, intercept = np.zeros_like(cross), np.zeros_like(bias)
    for task, i in enumerate(choices):
        mask = np.arange(len(bias)) % 6 // 3 == task
        coef[:, mask], intercept[mask] = models[i][0][:, mask], models[i][1][mask]
    return dict(cols=cols, mu=mu, scale=scale, coef=coef, bias=intercept), [penalties[i] for i in choices]


def evaluate(data, horizons, out):
    v, s, x, _, raw, base, truth = data['test']
    w = weights(v, s)
    viewers, ids = np.unique(v, return_inverse=True)
    report = dict(horizons_ms=horizons, counts={k: [len(set(d[0])), len(set(d[1])), len(d[0])]
                                               for k, d in data.items()}, models={})

    def score(name, pred, penalties=None):
        err = residual(truth, pred)
        values = np.stack([1000*np.linalg.norm(err[..., :3], axis=-1),
                           np.degrees(np.linalg.norm(err[..., 3:], axis=-1))], -1)
        by_viewer = np.zeros((len(viewers), len(horizons), 2))
        np.add.at(by_viewer, ids.ravel(), values*w[:, None, None]*len(viewers))
        mean = average(values, w)
        report['models'][name] = dict(mean=mean.mean(0).tolist(), horizons=mean.tolist(),
                                      viewers=by_viewer.tolist(), penalties=penalties)
        print(name, mean.mean(0), mean[-1], penalties, flush=True)

    score('BAF', raw)
    score('baseline', base)
    arms = dict(head=np.arange(27), upper=np.arange(87), lower=np.r_[0:27, 87:135],
                full=np.arange(135), shuffled=np.arange(135))
    for name, cols in arms.items():
        model, penalties = fit(data['train'], data['val'], cols, name == 'shuffled')
        np.savez(out / (name + '.npz'), horizons_ms=horizons, **model)
        score(name, predict(x, base, model), penalties)
    write_json(out / 'results.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['events', 'continuous'])
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=output_path)
    args = parser.parse_args()
    if args.mode == 'events':
        hs = json.loads((args.source/'dataset/frozen_manifest.json').read_text())['horizons_ms']
        records = event_records(args.source)
    else:
        hs = [40, 80, 120, 160, 200]
        records = continuous_records(args.source)
    args.destination.mkdir(parents=True, exist_ok=False)
    evaluate(collect(records), hs, args.destination)
