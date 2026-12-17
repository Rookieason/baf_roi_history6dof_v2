"""Read frozen lab models and aligned windows without invoking any training or preparation."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from baf_roi_joint.common import output_path


@torch.inference_mode()
def export(reference, destination):
    sys.path.insert(0, str(reference))
    from baf_training import BAF25Hz
    from body_assisted import HMDAdapter, HMDLeadCorrection
    from nymeria_data import in_anchor_basis

    root = reference / 'output'
    destination.mkdir(exist_ok=False, parents=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)

    def load(name):
        return torch.load(root / 'checkpoints' / (name + '.pt'), map_location='cpu', weights_only=True)

    norms = load('baf_norms')
    baf = BAF25Hz(norms)
    baf.load_state_dict(load('baf_training')['best_state'])
    adapter = HMDAdapter(norms)
    lead = HMDLeadCorrection(norms, load('hmd_cue_thresholds')['value'])
    for name, model in [('hmd_adapter', adapter), ('hmd_lead', lead)]:
        model.load_state_dict(load(name + '_selected')['model'])
    for model in (baf, adapter, lead):
        model.to(device).eval()

    with (root / 'tables/recording_splits.csv').open() as f:
        rows = list(csv.DictReader(f))
    for index, row in enumerate(rows):
        role = row['role']
        if role == 'expert_fit':
            continue
        batches = []
        for segment in sorted((root / 'aligned' / row['sequence_id']).glob('segment_*')):
            head, body, target, ticks = [
                np.load(segment / (key + '.npy'), mmap_mode='r')
                for key in ('head', 'body', 'target', 'ticks')]
            ticks = ticks[::5 if role == 'fusion_fit' else 1]
            assert ticks.min() >= 24 and ticks.max() + 5 < len(target)
            for start in range(0, len(ticks), 1024):
                t = ticks[start:start+1024, None]
                h = head[t + np.arange(-24, 1)]
                x = torch.from_numpy(in_anchor_basis(h, h[:, -1], True)).to(device)
                base = baf(x)
                refined = lead(x, adapter(x, base))
                truth = in_anchor_basis(target[t + np.arange(1, 6)], h[:, -1], False)
                batches.append((h[:, -5:], body[t + np.arange(-4, 1)], base.cpu().numpy(),
                                refined.cpu().numpy(), truth))
        print(index, role, sum(len(b[0]) for b in batches), flush=True)
        np.savez(destination / f'{index}.npz', split='train' if role == 'fusion_fit' else role,
                 viewer=row['participant_id'], session=row['sequence_id'],
                 **dict(zip(('head', 'body', 'base', 'refined', 'target'),
                            map(np.concatenate, zip(*batches)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('destination', type=output_path)
    args = parser.parse_args()
    export(args.reference.resolve(), args.destination)
