"""Scientific contract checks for joint timing, features, and frozen BAF reuse."""
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from baf_roi_joint.analysis import onsets,lag_correlation,following_head_onset
from baf_roi_joint.features import joint_features
from baf_roi_joint.model import JointInternalResidual
from baf_roi.runtime import Predictor,build_models
from baf_roi_heatmap_residual.model import InternalResidualFusion


class JointContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def arrays(self):
        t=np.arange(25)*.04
        p=np.zeros((25,3,3));p[:,1,0]=t;p[:,2,1]=t*.2
        q=np.zeros((25,3,4));q[...,3]=1
        return p,q,t,np.ones((25,3),bool)

    def test_onset_confirmation_and_lag_direction(self):
        x=np.zeros(100);x[15:25]=2;x[50:60]=2
        self.assertEqual(onsets(x).tolist(),[15,50])
        self.assertEqual(onsets(x[:16]).tolist(),[])
        y=np.roll(x,5)
        self.assertGreater(lag_correlation(x,y,5),.999)
        self.assertLess(lag_correlation(x,y,-5),.5)

    def test_first_head_rise_cannot_be_skipped(self):
        self.assertIsNone(following_head_onset(np.array([12,20]),10))
        self.assertEqual(following_head_onset(np.array([13,20]),10),13)
        self.assertIsNone(following_head_onset(np.array([26]),10))

    def test_feature_units_and_translation_invariance(self):
        p,q,t,m=self.arrays();f,mask=joint_features(p,q,t,m,[1,2])
        self.assertTrue(np.allclose(f[1:,0,6],1))
        self.assertFalse(mask[0].any())
        f2,_=joint_features(p+[300,-200,15],q,t,m,[1,2])
        np.testing.assert_allclose(f,f2,atol=1e-6)

    def test_shared_rotation_invariance(self):
        p,q,t,m=self.arrays();f,_=joint_features(p,q,t,m,[1,2])
        r=Rotation.from_euler('z',.7)
        moved=r.apply(p.reshape(-1,3)).reshape(p.shape)
        rotated=(r*Rotation.from_quat(q.reshape(-1,4))).as_quat().reshape(q.shape)
        f2,_=joint_features(moved,rotated,t,m,[1,2])
        np.testing.assert_allclose(f,f2,atol=1e-6)

    def test_invalid_held_and_future_sources(self):
        p,q,t,m=self.arrays();m[3,1]=False;p[3,1]=np.nan;q[3,1]=np.nan
        f,mask=joint_features(p,q,t,m,[1,2]);self.assertTrue(np.isfinite(f).all())
        self.assertFalse(mask[3,0]);self.assertFalse(mask[4,0])
        source=t.copy();source[5]=source[4]
        _,mask=joint_features(p,q,t,m,[1,2],source_timestamps_s=source)
        self.assertFalse(mask[5].any())
        with self.assertRaises(ValueError):joint_features(p,q,t,m,[1,2],source_timestamps_s=t+.01)

    def make_model(self,mode='joint'):
        torch.manual_seed(2)
        base=Predictor(build_models(),{'mean':[0.,0.,0.],'std':[1.,1.,1.]})
        model=JointInternalResidual(base,2,mode)
        history=torch.zeros(2,30,6,dtype=torch.float64);history[:,:,0]=torch.linspace(0,.1,30)
        inputs=dict(joint_features=torch.randn(2,25,2,12),joint_mask=torch.ones(2,25,2,dtype=torch.bool),
            joint_available=torch.ones(2,dtype=torch.bool),horizon_s=torch.tensor([[.05,.1],[.05,.1]]),alpha=torch.full((2,),.4))
        return base,model,inputs,history

    def test_no_targets_and_hmd_control_body_independent(self):
        _,model,inputs,h=self.make_model('hmd');model.eval()
        for head in model.residual.heads.values():head.head[-1].weight.data.fill_(.01)
        with torch.no_grad():
            first=model(inputs,h)
            inputs['joint_features'].fill_(900);inputs['joint_mask'].fill_(False)
            inputs['joint_available'].fill_(False)
            inputs['target_p']=torch.full((2,2,3),float('nan'))
            second=model(inputs,h)
        torch.testing.assert_close(first['p'],second['p'],rtol=0,atol=0)

    def test_identity_frozen_experts_and_joint_gradient(self):
        base,model,inputs,h=self.make_model();model.eval()
        with torch.no_grad():
            pred=model(inputs,h)
            ref=base.forecast_batch(h.numpy(),[50,100],initial_alpha=inputs['alpha'].numpy())
        np.testing.assert_allclose(pred['p'].numpy(),ref['positions_m'],atol=2e-6)
        self.assertTrue(model.is_zero_residual())
        for head in model.residual.heads.values():head.head[-1].weight.data.fill_(.01)
        model.train();pred=model(inputs,h)
        (pred['p'].sum()+pred['q'].sum()+pred['penalty'].sum()).backward()
        self.assertTrue(all(p.grad is None for p in model.experts.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.residual.spatial.parameters() if p.grad is not None),0)

    def test_exact_original_fallback(self):
        from baf_roi_joint.train import dispatch
        _,model,inputs,h=self.make_model();model.eval()
        batch={'base_p':torch.full((2,2,3),1.234567890123,dtype=torch.float64),
               'base_q':torch.full((2,2,4),.5,dtype=torch.float64),'inputs':inputs}
        with torch.no_grad():p,q=dispatch(model,model(inputs,h),batch)
        np.testing.assert_array_equal(p,batch['base_p'].numpy())
        for head in model.residual.heads.values():head.head[-1].weight.data.fill_(.01)
        inputs['joint_available'][0]=False
        with torch.no_grad():p,q=dispatch(model,model(inputs,h),batch)
        np.testing.assert_array_equal(p[0],batch['base_p'][0].numpy())

    def test_original_heatmap_path_still_supported(self):
        base,_,inputs,h=self.make_model()
        rf=dict(maps=torch.zeros(2,8,3,8,8),mask=torch.ones(2,8,dtype=torch.bool),
                timing=torch.zeros(2,8,2),rf_available=torch.ones(2,dtype=torch.bool),
                horizon_s=inputs['horizon_s'],alpha=inputs['alpha'])
        model=InternalResidualFusion(base).eval()
        with torch.no_grad():pred=model(rf,h)
        self.assertEqual(tuple(pred['p'].shape),(2,2,3))
        self.assertTrue(model.is_zero_residual())

    def test_full_horizon_rollout_preserves_shorter_forecasts(self):
        _,model,inputs,h=self.make_model();model.eval()
        for head in model.residual.heads.values():head.head[-1].weight.data.fill_(.01)
        inputs['horizon_s']=torch.tensor([list(range(50,1001,50))]*2)/1000
        with torch.no_grad():full=model(inputs,h)
        self.assertEqual(tuple(full['p'].shape),(2,20,3))
        self.assertEqual(full['rollout_positions_m'].shape[1],31)
        inputs['horizon_s']=torch.tensor([[.1,.2],[.1,.2]])
        with torch.no_grad():short=model(inputs,h)
        torch.testing.assert_close(full['p'][:,[1,3]],short['p'],atol=0,rtol=0)

    def test_plot_requires_same_origins_at_every_horizon(self):
        from baf_roi_joint.plot import validate_rows,METHODS
        rows=[dict(method=m,horizon_ms=h,participant_id='person',session='session',record_index=0,
                   origin_index=i,event_id=str(i),iou=.5) for m in METHODS for h in [50,1000] for i in [1,2]]
        self.assertEqual(validate_rows(rows,[50,1000])['origins_per_horizon'],2)
        with self.assertRaises(ValueError):validate_rows(rows[:-1],[50,1000])
        with self.assertRaises(ValueError):validate_rows(rows+[rows[0]],[50,1000])


if __name__=='__main__':unittest.main()
