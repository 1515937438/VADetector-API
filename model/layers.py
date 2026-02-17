import torch
import torch.nn as nn
from torch import FloatTensor
from torch.nn.parameter import Parameter
from scipy.spatial.distance import pdist, squareform
import torch.nn.functional as F
import numpy as np
import math


class DistanceAdj(nn.Module):
    def __init__(self, sigma, bias):
        super(DistanceAdj, self).__init__()
        self.w = nn.Parameter(torch.FloatTensor(1))
        self.b = nn.Parameter(torch.FloatTensor(1))
        self.w.data.fill_(sigma)
        self.b.data.fill_(bias)

    def forward(self, batch_size, seq_len):
        arith = np.arange(seq_len).reshape(-1, 1)
        dist = pdist(arith, metric='cityblock').astype(np.float32)
        dist = torch.from_numpy(squareform(dist)).cuda()
        dist = torch.exp(-torch.abs(self.w * dist ** 2 - self.b))
        dist = torch.unsqueeze(dist, 0).repeat(batch_size, 1, 1)

        return dist


class la_TCA(nn.Module):

    def __init__(self, d_model, dim_k, dim_v, n_heads, norm=None, mem_tokens=32):
        super().__init__()

        self.dim_v = dim_v
        self.dim_k = dim_k
        self.n_heads = n_heads
        self.norm = norm
        self.mem_tokens = mem_tokens

        self.pre_ln = nn.LayerNorm(d_model)

        self.q = nn.Linear(d_model, dim_k)
        self.k = nn.Linear(d_model, dim_k)
        self.v = nn.Linear(d_model, dim_v)
        self.o = nn.Linear(dim_v, d_model)

        self.norm_fact = 1.0 / math.sqrt(dim_k // n_heads)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.act = nn.Softmax(dim=-1)

        self.gate_local = nn.Linear(d_model, n_heads * (dim_v // n_heads), bias=True)
        self.gate_global = nn.Linear(d_model, n_heads * (dim_v // n_heads), bias=True)

    @staticmethod
    def _segment_mean_pool(x, m: int):
        B, T, D = x.shape
        if m <= 1:
            return x.mean(dim=1, keepdim=True)

        boundaries = torch.linspace(0, T, steps=m + 1, device=x.device).round().long()
        boundaries[0] = 0
        boundaries[-1] = T

        pooled = []
        for i in range(m):
            s = int(boundaries[i].item())
            e = int(boundaries[i + 1].item())
            if e <= s:
                e = min(T, s + 1)
            pooled.append(x[:, s:e, :].mean(dim=1, keepdim=True))
        return torch.cat(pooled, dim=1)

    def _elementwise_gate(self, gate_layer: nn.Linear, x_ln: torch.Tensor):
        B, T, _ = x_ln.shape
        H = self.n_heads
        dv_h = self.dim_v // H
        g = gate_layer(x_ln)       
        g = torch.sigmoid(g)               
        g = g.view(B, T, H, dv_h).permute(2, 0, 1, 3).contiguous()
        return g

    def forward(self, x, mask, adj=None):
        B, T, _ = x.shape
        H = self.n_heads
        dk_h = self.dim_k // H
        dv_h = self.dim_v // H

        x_ln = self.pre_ln(x)

        Q = self.q(x_ln).reshape(B, T, H, dk_h).permute(2, 0, 1, 3).contiguous()
        K = self.k(x_ln).reshape(B, T, H, dk_h).permute(2, 0, 1, 3).contiguous()
        V = self.v(x_ln).reshape(B, T, H, dv_h).permute(2, 0, 1, 3).contiguous()


        logits_local = torch.matmul(Q, K.permute(0, 1, 3, 2)) * self.norm_fact
        if adj is not None:
            logits_local = logits_local + adj

        logits_local = logits_local.masked_fill(mask.data.eq(0), -1e9)
        attn_local = self.act(logits_local)                
        out_local_h = torch.matmul(attn_local, V)     
        gL = self._elementwise_gate(self.gate_local, x_ln) 
        out_local_h = out_local_h * gL

        out_local = out_local_h.permute(1, 2, 0, 3).reshape(B, T, -1)


        m = max(1, min(self.mem_tokens, (T + 15) // 16))
        G = self._segment_mean_pool(x_ln, m)

        K_mem = self.k(G).reshape(B, m, H, dk_h).permute(2, 0, 1, 3).contiguous()
        V_mem = self.v(G).reshape(B, m, H, dv_h).permute(2, 0, 1, 3).contiguous() 

        logits_mem = torch.matmul(Q, K_mem.permute(0, 1, 3, 2)) * self.norm_fact 
        attn_mem = self.act(logits_mem)                                          
        out_glb_h = torch.matmul(attn_mem, V_mem)                             

        gG = self._elementwise_gate(self.gate_global, x_ln)      
        out_glb_h = out_glb_h * gG

        out_glb = out_glb_h.permute(1, 2, 0, 3).reshape(B, T, -1)

        alpha = torch.sigmoid(self.alpha)
        tmp = alpha * out_glb + (1.0 - alpha) * out_local

        if self.norm:
            tmp = torch.sqrt(F.relu(tmp)) - torch.sqrt(F.relu(-tmp))
            tmp = F.normalize(tmp)

        tmp = self.o(tmp).reshape(B, T, -1)
        return tmp