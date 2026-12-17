"""Hold validation and test fixed while reducing continuous training to the old event count."""
import argparse
from pathlib import Path

import numpy as np

from baf_roi_joint.common import output_path, write_json
from baf_roi_joint.regional import residual, predict
from baf_roi_joint.regional_eval import (average, collect, continuous_records, fit,
                                        weights)


def run(data, count=954):
    train = data['train']
    v, s, x, _, _, base, target = data['test']
    w = weights(v, s)
    rows = []
    for seed in range(5):
        idx = np.random.default_rng(seed).choice(len(train[0]), count, replace=False)
        subset = tuple(a[idx] for a in train)
        row = dict(seed=seed, count=count)
        for name, width in [('head', 27), ('full', 135)]:
            model, penalties = fit(subset, data['val'], np.arange(width))
            err = residual(target, predict(x, base, model))
            values = np.stack([1000*np.linalg.norm(err[..., :3], axis=-1),
                               np.degrees(np.linalg.norm(err[..., 3:], axis=-1))], -1)
            scores = average(values, w)
            row[name] = dict(mean=scores.mean(0).tolist(), last=scores[-1].tolist(),
                             penalties=penalties)
        rows.append(row)
        print(row, flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=output_path)
    args = parser.parse_args()
    write_json(args.destination, run(collect(continuous_records(args.source))))
