"""Read-only Nymeria access and strict experiment output containment."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

OUTPUT_ROOT = Path('/home/tonic/Projects/NSTC/EXTRA-DISC/Eason')
DEFAULT_SOURCE = Path('/home/tonic/Projects/NSTC/Jupyter/Adin/NYMERIA/DataPreparation/Nymeria_Streaming_Synthetic/nymeria-outside-motion-prepared')


def output_path(path):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or path == OUTPUT_ROOT.resolve():
        raise ValueError(f'Experiment outputs must be below {OUTPUT_ROOT}: {path}')
    return path


def write_json(path, value):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(v):
        if isinstance(v,np.generic): return v.item()
        if isinstance(v,Path): return str(v)
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(value, indent=2, allow_nan=False,default=convert) + '\n', encoding='utf-8')


def write_csv(path, rows):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def sequences(source):
    root = Path(source).resolve()
    doc = json.loads((root/'dataset.json').read_text())
    if (doc['sample_hz'] != 25 or doc['quaternion_order'] != 'xyzw'
            or doc['position_units'] != 'metres' or doc['partition_mode'] != 'outside_replay_cuts'):
        raise ValueError('Expected the canonical, outside-cut 25-Hz Nymeria motion release.')
    owners = {}
    for seq in doc['sequences'].values():
        pid, split = seq['participant_id'], seq['split']
        if pid in owners and owners[pid] != split: raise ValueError('Participant crosses splits.')
        owners[pid] = split
    return root, doc


def load_segment(root, segment, verify=True):
    path = (root/segment['path']).resolve()
    if not path.is_relative_to(root): raise ValueError('Source path escapes release.')
    if verify and sha256(path) != segment['sha256']: raise ValueError(f'Changed source: {path}')
    with np.load(path, allow_pickle=False) as f: a = {k: f[k] for k in f.files}
    t = a['timecode_ns']
    if not np.all(np.diff(t) == 40_000_000): raise ValueError('Non-contiguous source segment.')
    for prefix, valid in [('hmd', a['hmd_valid']), ('body', a['body_valid'].any(1))]:
        end = a[prefix+'_source_end_timecode_ns']
        if np.any(end[valid] > t[valid]): raise ValueError('A causal source donor lies in the future.')
    return a
