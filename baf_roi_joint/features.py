"""Independent, past-only joint feature function; no HMD or target dependency."""
import numpy as np
from scipy.spatial.transform import Rotation

FEATURE_NAMES = ('root_relative_x_m','root_relative_y_m','root_relative_z_m',
                 'orientation_x_rad','orientation_y_rad','orientation_z_rad',
                 'velocity_x_mps','velocity_y_mps','velocity_z_mps',
                 'angular_x_radps','angular_y_radps','angular_z_radps')


def joint_features(positions, quaternions_xyzw, timestamps_s, valid, joint_indices, root_index=0,
                   source_timestamps_s=None):
    """Return [T,J,12] features and [T,J] mask from ONE observed history only.

    Origins are the measured root at each tick; a single fixed orientation (the
    final observed root) rotates all vectors. Root translation and orientation
    changes remain in the velocity channels. Each backward difference uses its
    actual timestamp interval. Independent HMD/body world origins never mix.
    The first velocity is masked: no donor before this supplied window is read.
    Invalid poses are sanitized before quaternion operations.
    """
    p, q, t, valid = map(np.asarray, (positions, quaternions_xyzw, timestamps_s, valid))
    if p.ndim != 3 or p.shape[-1] != 3 or q.shape != (*p.shape[:2],4) or valid.shape != p.shape[:2]:
        raise ValueError('Expected positions[T,K,3], quaternions[T,K,4], validity[T,K].')
    if t.shape != (len(p),) or len(t)<2 or not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError('Need at least two increasing observed timestamps.')
    indices = np.asarray(joint_indices, dtype=int)
    if not len(indices) or (indices<0).any() or (indices>=p.shape[1]).any(): raise ValueError('Invalid joint indices.')
    ok = valid.astype(bool) & np.isfinite(p).all(-1) & np.isfinite(q).all(-1)
    norms = np.linalg.norm(q,axis=-1)
    ok &= np.abs(norms-1)<.02
    safe_q = np.where(ok[...,None],q,np.array([0.,0.,0.,1.]))
    safe_p = np.where(ok[...,None],p,0.)
    if not ok[-1,root_index]:
        return np.zeros((len(t),len(indices),12),np.float32),np.zeros((len(t),len(indices)),bool)
    basis = Rotation.from_quat(safe_q[-1,root_index]).inv()
    pos = safe_p[:,indices]
    rot = Rotation.from_quat(safe_q[:,indices].reshape(-1,4))
    relative_p = basis.apply((pos-safe_p[:,root_index,None]).reshape(-1,3)).reshape(pos.shape)
    relative_q = (basis*rot).as_rotvec().reshape(pos.shape)
    vel = np.zeros_like(pos,dtype=float); angular = np.zeros_like(vel)
    donor=t if source_timestamps_s is None else np.asarray(source_timestamps_s)
    if donor.shape!=t.shape or not np.isfinite(donor).all() or (donor>t+1e-7).any():
        raise ValueError('Source timestamps must be finite, aligned and never later than queries.')
    dt = np.diff(donor)
    good_dt=(dt>0)&(dt<=.081)
    safe_dt=np.maximum(dt,1e-9)
    vel[1:] = basis.apply((np.diff(pos,axis=0)/safe_dt[:,None,None]).reshape(-1,3)).reshape(vel[1:].shape)
    rotations = safe_q[:,indices]
    dq = Rotation.from_quat(rotations[1:].reshape(-1,4))*Rotation.from_quat(rotations[:-1].reshape(-1,4)).inv()
    angular[1:] = basis.apply(dq.as_rotvec()).reshape(angular[1:].shape)/safe_dt[:,None,None]
    mask = ok[:,indices] & ok[:,root_index,None]
    mask[1:] &= ok[:-1,indices] & good_dt[:,None]
    mask[0] = False
    values = np.concatenate((relative_p,relative_q,vel,angular),-1)
    return np.where(mask[...,None],values,0).astype(np.float32), mask
