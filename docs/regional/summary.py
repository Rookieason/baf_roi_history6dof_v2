"""Paired viewer bootstrap. A positive difference favors synchronized body inputs."""
import json
from pathlib import Path

import numpy as np

for path in sorted(Path(__file__).parent.glob('*.json')):
    report = json.loads(path.read_text())
    if path.stem == 'size_control':
        for arm in ('head', 'full'):
            print(path.stem, arm, np.mean([row[arm]['mean'] for row in report], axis=0))
        continue
    print(path.stem, report['counts'])
    hs = report['horizons_ms']
    models = report['models']
    for name, m in models.items():
        print(name, np.round(m['mean'], 5), np.round(m['horizons'][hs.index(200)], 5))
    diff = np.array(models['head']['viewers']) - models['full']['viewers']
    samples = np.random.default_rng(42).integers(len(diff), size=(50000, len(diff)))
    for label, delta in [('all', diff.mean(1)), ('200ms', diff[:, hs.index(200)])]:
        ci = np.percentile(delta[samples].mean(1), [2.5, 97.5], axis=0)
        print(label, 'wins', (delta > 0).sum(0), 'mean', delta.mean(0), '95% CI', ci)
    print('head - full by horizon', diff.mean(0).round(5))
