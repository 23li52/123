import math

import torch
from torch import nn
import torch.nn.functional as F
import FrEIA.framework as Ff
import FrEIA.modules as Fm

from .freia_utils import FusionCouplingLayer


class GaussianMixturePrior(nn.Module):
    def __init__(self, num_components=4, dim=128):
        super().__init__()
        self.num_components = num_components
        self.dim = dim
        
        self.logits = nn.Parameter(torch.zeros(num_components))
        self.means = nn.Parameter(torch.randn(num_components, dim) * 0.02)
        self.log_sigma = nn.Parameter(torch.zeros(num_components, dim))
    
    def log_prob(self, z):
        # z: [B, C] or [B, C, H, W]
        if len(z.shape) == 4:
            B, C, H, W = z.shape
            z_flat = z.view(B, C, -1).transpose(1, 2).contiguous().view(B * H * W, C)
        else:
            B, C = z.shape
            z_flat = z
            H = W = 1
        
        z_expand = z_flat.unsqueeze(1)              # [B*H*W, 1, D]
        mu = self.means.unsqueeze(0)              # [1, K, D]
        log_sigma = self.log_sigma.unsqueeze(0)   # [1, K, D]
        
        inv_sigma = torch.exp(-log_sigma)
        quad = ((z_expand - mu) * inv_sigma) ** 2
        
        log_det = log_sigma.sum(dim=-1)           # [1, K]
        log_base = -0.5 * (quad.sum(dim=-1) + C * math.log(2 * math.pi)) - log_det
        
        log_pi = F.log_softmax(self.logits, dim=0).unsqueeze(0)
        log_mix = torch.logsumexp(log_pi + log_base, dim=1)
        
        if H > 1 and W > 1:
            log_mix = log_mix.view(B, H, W).sum(dim=(1, 2))
        else:
            log_mix = log_mix.view(B, -1).sum(dim=1)
        
        return log_mix
    
    def separation_loss(self, tau=1.0):
        dist = torch.cdist(self.means, self.means, p=2) ** 2
        mask = 1.0 - torch.eye(self.num_components, device=dist.device)
        return (torch.exp(-dist / tau) * mask).sum() / (self.num_components * (self.num_components - 1))
    
    def forward(self, z):
        return self.log_prob(z)



def subnet_conv(dims_in, dims_out):
    return nn.Sequential(nn.Conv2d(dims_in, dims_in, 3, 1, 1), nn.ReLU(True), nn.Conv2d(dims_in, dims_out, 3, 1, 1))

def subnet_conv_bn(dims_in, dims_out):
    return nn.Sequential(nn.Conv2d(dims_in, dims_in, 3, 1, 1), nn.BatchNorm2d(dims_in), nn.ReLU(True), nn.Conv2d(dims_in, dims_out, 3, 1, 1))

class subnet_conv_ln(nn.Module):

    def __init__(self, dim_in, dim_out):
        super().__init__()
        dim_mid = dim_in
        self.conv1 = nn.Conv2d(dim_in, dim_mid, 3, 1, 1)
        self.ln = nn.LayerNorm(dim_mid)
        self.relu = nn.ReLU(True)
        self.conv2 = nn.Conv2d(dim_mid, dim_out, 3, 1, 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.ln(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = self.relu(out)
        out = self.conv2(out)

        return out

def single_parallel_flows(c_feat, c_cond, n_block, clamp_alpha, subnet=subnet_conv_ln):
    flows = Ff.SequenceINN(c_feat, 1, 1)
    print('Build parallel flows: channels:{}, block:{}, cond:{}'.format(c_feat, n_block, c_cond))
    for k in range(n_block):
        flows.append(Fm.AllInOneBlock, cond=0, cond_shape=(c_cond, 1, 1), subnet_constructor=subnet, affine_clamping=clamp_alpha,
            global_affine_type='SOFTPLUS')
    return flows

def build_msflow_model(c, c_feats):
    c_conds = c.c_conds
    n_blocks = c.parallel_blocks
    clamp_alpha = c.clamp_alpha
    parallel_flows = []
    for c_feat, c_cond, n_block in zip(c_feats, c_conds, n_blocks):
        parallel_flows.append(
            single_parallel_flows(c_feat, c_cond, n_block, clamp_alpha, subnet=subnet_conv_ln))
    
    print("Build fusion flow with channels", c_feats)
    nodes = list()
    n_inputs = len(c_feats)
    for idx, c_feat in enumerate(c_feats):
        nodes.append(Ff.InputNode(c_feat, 1, 1, name='input{}'.format(idx)))
    for idx in range(n_inputs):
        nodes.append(Ff.Node(nodes[-n_inputs], Fm.PermuteRandom, {}, name='permute_{}'.format(idx)))
    
    subnet_args = {}
    if hasattr(c, 'use_attention') and c.use_attention:
        subnet_args['use_attention'] = c.use_attention
    
    nodes.append(Ff.Node([(nodes[-n_inputs+i], 0) for i in range(n_inputs)], FusionCouplingLayer, 
                         {'clamp': clamp_alpha, 'subnet_args': subnet_args}, name='fusion flow'))
    
    for idx, c_feat in enumerate(c_feats):
        nodes.append(Ff.OutputNode(eval('nodes[-idx-1].out{}'.format(idx)), name='output_{}'.format(idx)))
    fusion_flow = Ff.GraphINN(nodes)

    gmm_priors = None
    if hasattr(c, 'use_gmm_prior') and c.use_gmm_prior:
        gmm_priors = [GaussianMixturePrior(num_components=c.num_gmm_components, dim=c_feat) 
                      for c_feat in c_feats]
        print(f"Using GMM prior with {c.num_gmm_components} components")
    else:
        print("Using standard Gaussian prior")

    return parallel_flows, fusion_flow, gmm_priors
