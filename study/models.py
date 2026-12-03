"""Model definitions.

EEGMamba_Bi's module names (proj, mamba_fwd, mamba_bwd, head) must stay identical
to backend word_haku_api/music_ai/emotion_model.py::EEGMamba so exported
state_dicts load there. The backend builds it with d_model=64.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGMamba_Bi(nn.Module):
    def __init__(self, n_ch, seq_len, d_model=64):
        super().__init__()
        from mamba_ssm import Mamba

        self.proj = nn.Linear(n_ch, d_model)
        self.mamba_fwd = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.head = nn.Linear(d_model * 2, 2)

    def forward(self, x):
        x = self.proj(x.permute(0, 2, 1))
        f_out = self.mamba_fwd(x)
        b_out = self.mamba_bwd(x.flip(1)).flip(1)
        return self.head(torch.cat([f_out.mean(1), b_out.mean(1)], dim=1))


class EEGTransformer(nn.Module):
    def __init__(self, n_ch, seq_len, d_model=64):
        super().__init__()
        self.proj = nn.Linear(n_ch, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, 4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x):
        x = self.proj(x.permute(0, 2, 1)) + self.pos
        return self.head(self.encoder(x).mean(dim=1))


class _GraphLayer(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.w = nn.Parameter(torch.empty(in_f, out_f))
        nn.init.xavier_uniform_(self.w)

    def forward(self, x, adj):
        return F.relu(torch.matmul(adj, torch.matmul(x, self.w)))


class AT_DGNN(nn.Module):
    """Same structure as the previous Colab version; temporal kernels scale with fs."""

    def __init__(self, n_ch, seq_len, d_model=64, fs=256):
        super().__init__()
        ks = [max(3, int(fs * r)) | 1 for r in (0.5, 0.25, 0.125)]
        self.temp_convs = nn.ModuleList([nn.Conv2d(1, 1, (1, k), padding=(0, k // 2)) for k in ks])
        self.bn_t = nn.BatchNorm2d(3)
        self.input_proj = nn.Linear(1, d_model // n_ch)
        self.d_model = d_model
        self.mha = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.tcn = nn.Sequential(nn.Conv1d(d_model, d_model, 3, padding=1), nn.BatchNorm1d(d_model), nn.ReLU())
        self.gnn_recovery = nn.Linear(d_model, n_ch)
        self.gnn_in = nn.Linear(seq_len, 32)
        self.stacked_gnn = nn.ModuleList([_GraphLayer(32, 32) for _ in range(3)])
        self.fc = nn.Linear(n_ch * 32, 2)

    def forward(self, x):
        B, C, T = x.shape
        h = torch.cat([conv(x.unsqueeze(1))[..., :T] for conv in self.temp_convs], dim=1)
        h = self.bn_t(h).mean(dim=1)
        h = self.input_proj(h.permute(0, 2, 1).unsqueeze(-1)).reshape(B, T, self.d_model)
        a, _ = self.mha(h, h, h)
        h = self.tcn((h + a).permute(0, 2, 1))
        nodes = self.gnn_in(self.gnn_recovery(h.permute(0, 2, 1)).permute(0, 2, 1))
        for g in self.stacked_gnn:
            adj = F.softmax(torch.matmul(nodes, nodes.transpose(1, 2)), dim=-1)
            nodes = g(nodes, adj)
        return self.fc(nodes.reshape(B, -1))


def build_model(name, n_ch, seq_len, d_model=64, fs=256):
    if name == "Mamba_Bi":
        return EEGMamba_Bi(n_ch, seq_len, d_model)
    if name == "Transformer":
        return EEGTransformer(n_ch, seq_len, d_model)
    if name == "AT-DGNN":
        return AT_DGNN(n_ch, seq_len, d_model, fs)
    raise ValueError(f"unknown model {name}")
