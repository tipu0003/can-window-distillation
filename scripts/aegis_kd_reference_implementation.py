"""Network blocks and losses extracted from DOI 10.5281/zenodo.22005949 (CC BY 4.0)."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class AEGISConfig:
    seed: int = 2026
    seq_len: int = 64
    patch_scales: Tuple[int, ...] = (4, 8, 16, 32)
    train_overlap: float = 0.50
    batch_size_teacher: int = 256
    batch_size_student: int = 256
    lr_teacher: float = 5e-4
    lr_student: float = 3e-4
    lr_mardc: float = 1e-4
    weight_decay_teacher: float = 1e-4
    weight_decay_student: float = 1e-4
    epochs_teacher: int = 20
    epochs_student: int = 20
    counterfactual_prob: float = 0.30
    counterfactual_margin: float = 0.20
    mask_ratio: float = 0.15
    ot_epsilon: float = 0.05
    sinkhorn_iters: int = 20
    mardc_warmup_epochs: int = 8
    alpha: float = 0.025
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight

class DepthwiseCausalConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, dilation=dilation)
        self.proj = nn.Linear(dim, dim)
        self.norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = y.transpose(1, 2)
        y = F.pad(y, (self.pad, 0))
        y = self.conv(y).transpose(1, 2)
        return x + self.proj(F.gelu(y))

class DiagonalSSMBlock(nn.Module):
    """Compact diagonal selective state-space block.

    This is a practical PyTorch approximation of the paper's selective SSM path.
    It uses input-dependent gates and a diagonal recurrent state update.
    """

    def __init__(self, dim: int, state_dim: int = 16):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.norm = RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * state_dim)
        self.out_proj = nn.Linear(state_dim, dim)
        self.a_log = nn.Parameter(torch.randn(state_dim) * 0.02 - 1.0)
        self.d = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        z = self.norm(x)
        u, gate = self.in_proj(z).chunk(2, dim=-1)
        gate = torch.sigmoid(gate)
        a = -torch.exp(self.a_log).view(1, 1, -1)
        h = torch.zeros(b, self.state_dim, device=x.device, dtype=x.dtype)
        outs = []
        for i in range(t):
            h = torch.exp(a[:, 0, :]) * h + gate[:, i, :] * u[:, i, :]
            outs.append(h)
        y = torch.stack(outs, dim=1)
        return x + self.out_proj(y) + 0.05 * self.d * x

class FeatureGraphExpert(nn.Module):
    def __init__(self, dim: int, num_groups: int = 8, top_k: int = 3):
        super().__init__()
        self.num_groups = num_groups
        self.top_k = min(top_k, num_groups)
        self.node_proj = nn.Linear(dim, num_groups * dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.last_adj: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=1)
        nodes = self.node_proj(pooled).view(x.size(0), self.num_groups, x.size(-1))
        q = self.q(nodes)
        k = self.k(nodes)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(x.size(-1))
        vals, idx = torch.topk(att, k=self.top_k, dim=-1)
        sparse = torch.full_like(att, -1e4)
        sparse.scatter_(-1, idx, vals)
        adj = torch.softmax(sparse, dim=-1)
        self.last_adj = adj.detach()
        g = torch.matmul(adj, self.v(nodes)).mean(dim=1)
        return x + self.out(g).unsqueeze(1)

class GRMSSSMTeacher(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_groups: int = 8):
        super().__init__()
        self.adapter = nn.Linear(input_dim, hidden_dim)
        self.local = nn.Sequential(
            DepthwiseCausalConv(hidden_dim, 5, 1),
            DepthwiseCausalConv(hidden_dim, 5, 2),
            DepthwiseCausalConv(hidden_dim, 5, 4),
        )
        self.ssm = nn.Sequential(DiagonalSSMBlock(hidden_dim, 24), DiagonalSSMBlock(hidden_dim, 24))
        self.graph = FeatureGraphExpert(hidden_dim, num_groups=num_groups)
        self.router = nn.Linear(hidden_dim, 3)
        self.fuse_norm = RMSNorm(hidden_dim)
        self.recon = nn.Linear(hidden_dim, input_dim)
        self.next_head = nn.Linear(hidden_dim, input_dim)
        self.mu_head = nn.Linear(hidden_dim, input_dim)
        self.logvar_head = nn.Linear(hidden_dim, input_dim)
        self.score_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.adapter(x)
        e1 = self.local(z)
        e2 = self.ssm(z)
        e3 = self.graph(z)
        logits = self.router(z)
        # top-2 sparse router
        topv, topi = torch.topk(logits, k=2, dim=-1)
        sparse = torch.full_like(logits, -1e4)
        sparse.scatter_(-1, topi, topv)
        r = torch.softmax(sparse, dim=-1)
        h = r[..., 0:1] * e1 + r[..., 1:2] * e2 + r[..., 2:3] * e3
        h = self.fuse_norm(h)
        recon = self.recon(h)
        next_pred = self.next_head(h)
        mu = self.mu_head(h)
        logvar = torch.clamp(self.logvar_head(h), -6, 4)
        token_score = F.softplus(self.score_head(h)).squeeze(-1)
        score = token_score.mean(dim=1)
        return {
            "h": h,
            "recon": recon,
            "next": next_pred,
            "mu": mu,
            "logvar": logvar,
            "token_score": token_score,
            "score": score,
            "router": r,
            "adj": self.graph.last_adj,
        }

class MicroSSMStudent(nn.Module):
    """28K-style compact microSSM student path."""

    def __init__(self, input_dim: int, width: int = 32):
        super().__init__()
        self.adapter = nn.Linear(input_dim, 24)
        self.norm0 = RMSNorm(24)
        self.stem = DepthwiseCausalConv(24, kernel_size=5, dilation=1)
        self.block1 = DiagonalSSMBlock(24, state_dim=8)
        self.block2 = DepthwiseCausalConv(24, kernel_size=5, dilation=2)
        self.up = nn.Linear(24, width)
        self.block3 = DiagonalSSMBlock(width, state_dim=12)
        self.block4 = nn.Sequential(RMSNorm(width), nn.Linear(width, width), nn.GELU(), RMSNorm(width))
        self.recon = nn.Linear(width, input_dim)
        self.mu_head = nn.Linear(width, input_dim)
        self.logvar_head = nn.Linear(width, input_dim)
        self.score_head = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, 1))
        self.topology_head = nn.Linear(width, 8 * 8)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.norm0(self.adapter(x))
        h = self.stem(h)
        h = self.block1(h)
        h = self.block2(h)
        h = self.up(h)
        h = self.block3(h)
        h = h + self.block4(h)
        recon = self.recon(h)
        mu = self.mu_head(h)
        logvar = torch.clamp(self.logvar_head(h), -6, 4)
        token_score = F.softplus(self.score_head(h)).squeeze(-1)
        score = token_score.mean(dim=1)
        topo_raw = self.topology_head(h.mean(dim=1)).view(x.size(0), 8, 8)
        topo = torch.softmax(topo_raw, dim=-1)
        return {
            "h": h,
            "recon": recon,
            "mu": mu,
            "logvar": logvar,
            "token_score": token_score,
            "score": score,
            "adj": topo,
        }

class MARDC(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, num_losses: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, num_losses),
        )

    def forward(self, reliability: torch.Tensor, disagreement: torch.Tensor, hardness: torch.Tensor,
                progress: float, grad_compat: torch.Tensor) -> torch.Tensor:
        p = torch.full_like(reliability, float(progress))
        x = torch.stack([reliability, disagreement, hardness, p, grad_compat], dim=-1)
        return torch.softmax(self.net(x), dim=-1)

def masked_reconstruction_loss(pred: torch.Tensor, x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    if mask_ratio <= 0:
        return F.smooth_l1_loss(pred, x)
    mask = torch.rand_like(x[..., :1]) < mask_ratio
    if mask.sum() == 0:
        return F.smooth_l1_loss(pred, x)
    return F.smooth_l1_loss(pred[mask.expand_as(x)], x[mask.expand_as(x)])

def heteroscedastic_nll(mu: torch.Tensor, logvar: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-logvar)
    return 0.5 * ((x - mu).pow(2) * inv_var + logvar).mean()

def contrastive_normal_loss(h: torch.Tensor) -> torch.Tensor:
    # variance regularization to avoid representation collapse, label-free
    z = F.normalize(h.mean(dim=1), dim=-1)
    sim = torch.matmul(z, z.t())
    eye = torch.eye(sim.size(0), device=sim.device)
    return (sim * (1 - eye)).pow(2).mean()

def sinkhorn_transport(cost: torch.Tensor, epsilon: float, iters: int) -> torch.Tensor:
    # cost: B x Tt x Ts
    b, n, m = cost.shape
    log_k = -cost / epsilon
    log_u = torch.zeros(b, n, device=cost.device)
    log_v = torch.zeros(b, m, device=cost.device)
    log_a = torch.full((b, n), -math.log(n), device=cost.device)
    log_b = torch.full((b, m), -math.log(m), device=cost.device)
    for _ in range(iters):
        log_u = log_a - torch.logsumexp(log_k + log_v.unsqueeze(1), dim=2)
        log_v = log_b - torch.logsumexp(log_k + log_u.unsqueeze(2), dim=1)
    log_gamma = log_k + log_u.unsqueeze(2) + log_v.unsqueeze(1)
    return torch.exp(log_gamma)

def rumot_losses(
    teacher_out: Dict[str, torch.Tensor],
    student_out: Dict[str, torch.Tensor],
    x: torch.Tensor,
    x_cf: torch.Tensor,
    student_cf: Dict[str, torch.Tensor],
    cfg: AEGISConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Score-distribution transfer across tokens
    t_prob = torch.softmax(teacher_out["token_score"].detach(), dim=-1)
    s_log_prob = torch.log_softmax(student_out["token_score"], dim=-1)
    l_score = F.kl_div(s_log_prob, t_prob, reduction="batchmean")

    # OT token manifold transfer with projected/normalized hidden states
    ht = F.normalize(teacher_out["h"].detach(), dim=-1)
    hs = F.normalize(student_out["h"], dim=-1)
    if ht.size(-1) != hs.size(-1):
        min_dim = min(ht.size(-1), hs.size(-1))
        ht = ht[..., :min_dim]
        hs = hs[..., :min_dim]
    cost = torch.cdist(ht, hs, p=2).pow(2)
    gamma = sinkhorn_transport(cost, cfg.ot_epsilon, cfg.sinkhorn_iters)
    l_ot = (gamma * cost).sum(dim=(1, 2)).mean()

    # Topology transfer
    if teacher_out.get("adj") is not None and student_out.get("adj") is not None:
        at = teacher_out["adj"].detach()
        as_ = student_out["adj"]
        n = min(at.size(-1), as_.size(-1))
        l_graph = F.mse_loss(as_[:, :n, :n], at[:, :n, :n])
    else:
        l_graph = torch.zeros((), device=x.device)

    # Uncertainty transfer
    l_unc = F.l1_loss(student_out["mu"], teacher_out["mu"].detach()) + F.l1_loss(
        student_out["logvar"], teacher_out["logvar"].detach()
    )

    # Counterfactual ranking transfer
    l_rank = F.relu(cfg.counterfactual_margin - student_cf["score"] + student_out["score"]).mean()
    return l_score, l_ot, l_graph, l_unc, l_rank
