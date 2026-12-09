"""Replace only the auxiliary encoder; reuse the exact internal BAF residual rollout."""
import torch
from torch import nn
from baf_roi_heatmap_residual.model import InternalResidualFusion,LatentResidualHead,ResidualConfig


class JointResidualFeatures(nn.Module):
    def __init__(self,joints,config,latent_dims,modality='joint'):
        super().__init__();self.modality=modality;self.hidden=config.hidden
        self.spatial=nn.Sequential(nn.Linear(joints*13,64),nn.GELU(),nn.Linear(64,config.hidden),nn.GELU())
        self.temporal=nn.GRUCell(config.hidden,config.hidden)
        self.heads=nn.ModuleDict({n:LatentResidualHead(size,config) for n,size in latent_dims.items()})

    def encode(self,inputs):
        values,mask=inputs['joint_features'],inputs['joint_mask'].bool()
        if values.ndim!=4 or values.shape[-1]!=12 or mask.shape!=values.shape[:-1]:
            raise ValueError('Expected joint features[B,T,J,12] and mask[B,T,J].')
        values=torch.where(mask[...,None],values,torch.zeros_like(values))
        if not torch.isfinite(values).all():raise ValueError('Nonfinite valid joint feature.')
        if self.modality=='hmd':
            values=torch.zeros_like(values);mask=torch.zeros_like(mask)
        x=torch.cat((values,mask[...,None].to(values)),dim=-1).flatten(2)
        x=self.spatial(x.float());state=x.new_zeros((len(x),self.hidden))
        for i in range(x.shape[1]):state=self.temporal(x[:,i],state)
        return state

    def is_zero(self):
        return all(not torch.count_nonzero(p).item() for h in self.heads.values() for p in h.head[-1].parameters())


class JointInternalResidual(InternalResidualFusion):
    def __init__(self,baseline,joints,modality='joint',config=None):
        if modality not in ('joint','hmd'):raise ValueError('Unknown auxiliary modality.')
        super().__init__(baseline,config or ResidualConfig())
        dims={n:self.experts[n].translation_head[0].in_features for n in ('focused','explorer')}
        self.residual=JointResidualFeatures(joints,self.config,dims,modality)
        self.modality=modality

    def _check_context_batch(self,inputs,batch):
        if inputs['joint_features'].shape[0]!=batch:raise ValueError('Joint and HMD batches differ.')

    def forward(self,inputs,histories):
        # Whitelist observed inputs; cached endpoints and targets cannot enter here.
        causal={k:inputs[k] for k in ('joint_features','joint_mask','horizon_s','alpha')}
        causal['rf_available']=(inputs['joint_available'].bool() if self.modality=='joint'
                                else torch.ones(len(histories),dtype=torch.bool,device=histories.device))
        return super().forward(causal,histories)

    def specification(self):
        spec=super().specification()
        spec.update(method='baf_roi_joint',modality=self.modality,
            auxiliary_encoder='Observed joint features and masks -> MLP -> temporal GRU, once per decision.',
            joint_encoder_replaces='CSI spatial/temporal encoder only; original BAF rollout is inherited.',
            hmd_control='Identical auxiliary/residual capacity; joint values and masks zeroed before encoding.',
            input_exclusions=['completed_BAF_forecast','future_pose','future_joint','ROI_labels'])
        spec.pop('rf_encoder',None)
        return spec
