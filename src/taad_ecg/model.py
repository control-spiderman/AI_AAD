"""ECG backbone used by the published TAAD-ECG model."""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ------------------------- ECA & Residual -------------------------
class ECABlock1D(nn.Module):
    def __init__(self, b: int = 1, gamma: int = 2):
        super().__init__()
        self.b = b
        self.gamma = gamma
        self.convs = nn.ModuleDict()

    @staticmethod
    def _ks(c: int, b: int, gamma: int) -> int:
        k = int(abs((math.log2(c) + b) / gamma))
        return k if k % 2 == 1 else k + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        k = self._ks(C, self.b, self.gamma)
        key = f"{C}_{k}"

        if key not in self.convs:
            # Dynamic ECA kernels must be created on the input device and dtype.
            conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
            conv = conv.to(device=x.device, dtype=x.dtype)
            self.convs[key] = conv
        conv = self.convs[key]

        # Keep dynamically created kernels aligned after model dtype/device moves.
        if conv.weight.dtype != x.dtype or conv.weight.device != x.device:
            self.convs[key] = conv.to(device=x.device, dtype=x.dtype)
            conv = self.convs[key]

        gap = x.mean(dim=-1, keepdim=True)               # (B,C,1)
        attn = torch.sigmoid(conv(gap.transpose(1, 2)))  # (B,1,C)
        attn = attn.transpose(1, 2)                      # (B,C,1)
        return x * attn

class TemporalASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilations=(1, 2, 4, 8)):
        super().__init__()
        assert out_ch % len(dilations) == 0
        per = out_ch // len(dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, per, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(per),
                nn.ReLU(inplace=True),
            ) for d in dilations
        ])
        self.proj = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        y = torch.cat([b(x) for b in self.branches], dim=1)
        return self.proj(y)


class FiLM2d(nn.Module):
    """Apply age/sex-conditioned channel-wise scale and shift."""
    def __init__(self, age_in: int, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(age_in, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2 * channels)  # [gamma, beta]
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, age: Tensor) -> Tensor:
        # x: (B,C,T), age: (B,2)
        B, C, T = x.shape
        gb = self.net(age)                      # (B, 2C)
        gamma, beta = gb.chunk(2, dim=-1)       # (B,C), (B,C)
        gamma = gamma.unsqueeze(-1)             # (B,C,1)
        beta  = beta.unsqueeze(-1)              # (B,C,1)
        return x * (1.0 + gamma) + beta


class Bottleneck1DPreAct(nn.Module):
    expansion = 4
    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        use_eca: bool = True,
        groups: int = 1,
        width_per_group: int = 64,
        norm_layer=nn.BatchNorm1d,
        drop_path: float = 0.0,
    ):
        super().__init__()
        width = int(planes * (width_per_group / 64.)) * groups

        self.bn1 = norm_layer(inplanes)
        self.conv1 = nn.Conv1d(inplanes, width, kernel_size=1, bias=False)

        self.bn2 = norm_layer(width)
        # Stride is applied only in this convolution, as in ResNet.
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, stride=stride,
                               padding=dilation, dilation=dilation, groups=groups, bias=False)

        self.bn3 = norm_layer(width)
        self.conv3 = nn.Conv1d(width, planes * self.expansion, kernel_size=1, bias=False)

        self.downsample = None
        if stride != 1 or inplanes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv1d(inplanes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
            )

        self.eca = ECABlock1D() if use_eca else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = F.relu(self.bn1(x), inplace=True)
        out = self.conv1(out)

        out = F.relu(self.bn2(out), inplace=True)
        out = self.conv2(out)

        out = F.relu(self.bn3(out), inplace=True)
        out = self.conv3(out)

        out = self.eca(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = identity + self.drop_path(out)
        return out

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x / keep_prob * random_tensor

def _check(t: torch.Tensor, name: str):
    td = t.detach()
    if torch.isfinite(td).all():
        return
    # Numerically stable channel statistics.
    n_nan = torch.isnan(td).sum().item()
    n_inf = torch.isinf(td).sum().item()
    finite = td[torch.isfinite(td)]
    finite_min = finite.min().item() if finite.numel() > 0 else float('nan')
    finite_max = finite.max().item() if finite.numel() > 0 else float('nan')
    raise RuntimeError(
        f"[NaN/Inf] {name}: shape={tuple(td.shape)}, dtype={td.dtype}, device={td.device} | "
        f"n_nan={n_nan}, n_inf={n_inf}, finite_min={finite_min:.3e}, finite_max={finite_max:.3e}"
    )

# ---------------------- High-resolution XResNet1D-101 ----------------------
class XResNet1D101_HiRes(nn.Module):
    """
    Input: (B, 12, 1024), age: (B, 2).
    Two downsampling stages preserve temporal resolution; dilation expands the
    receptive field in deeper stages. Output shape is (B, C_out, 256).
    """
    def __init__(
        self,
        c_out: int = 256,
        stem_channels: int = 32,
        base_planes: int = 32,
        block_layers: Sequence[int] = (3, 4, 23, 3),
        use_eca: bool = True,
        age_in: int = 2,
        film_hidden: int = 64,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        Block = Bottleneck1DPreAct
        self.inplanes = stem_channels

        # ---- Stem ----
        self.stem = nn.Sequential(
            nn.Conv1d(12, stem_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)  # 1024 -> 512
        )

        # ---- Stages ----
        # Stage 1 performs the second and final temporal downsampling.
        # Later stages use dilation while keeping T=256.
        planes_list = [base_planes, base_planes*2, base_planes*4, base_planes*4]
        strides     = [2, 1, 1, 1]
        dilations   = [1, 2, 4, 8]

        total_blocks = sum(block_layers)
        dp_idx = 0

        self.stage1 = self._make_layer(Block, planes_list[0], block_layers[0],
                                       stride=strides[0], dilation=dilations[0],
                                       use_eca=use_eca, drop_path_rate=drop_path_rate,
                                       dp_idx_start=dp_idx, total_blocks=total_blocks)
        dp_idx += block_layers[0]

        self.stage2 = self._make_layer(Block, planes_list[1], block_layers[1],
                                       stride=strides[1], dilation=dilations[1],
                                       use_eca=use_eca, drop_path_rate=drop_path_rate,
                                       dp_idx_start=dp_idx, total_blocks=total_blocks)
        dp_idx += block_layers[1]

        self.stage3 = self._make_layer(Block, planes_list[2], block_layers[2],
                                       stride=strides[2], dilation=dilations[2],
                                       use_eca=use_eca, drop_path_rate=drop_path_rate,
                                       dp_idx_start=dp_idx, total_blocks=total_blocks)
        dp_idx += block_layers[2]

        self.stage4 = self._make_layer(Block, planes_list[3], block_layers[3],
                                       stride=strides[3], dilation=dilations[3],
                                       use_eca=use_eca, drop_path_rate=drop_path_rate,
                                       dp_idx_start=dp_idx, total_blocks=total_blocks)

        # Project to the requested output width.
        self.proj_out = nn.Sequential(
            nn.Conv1d(planes_list[3] * Block.expansion, c_out, kernel_size=1, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        )

        self.aspp = TemporalASPP(in_ch=planes_list[3] * Block.expansion, out_ch=planes_list[3] * Block.expansion,
                                 dilations=(1, 2, 4, 8))

        # ---- FiLM conditioning from age(2) on each stage output ----
        self.film1 = FiLM2d(age_in=age_in, channels=planes_list[0]*Block.expansion, hidden=film_hidden)
        self.film2 = FiLM2d(age_in=age_in, channels=planes_list[1]*Block.expansion, hidden=film_hidden)
        self.film3 = FiLM2d(age_in=age_in, channels=planes_list[2]*Block.expansion, hidden=film_hidden)
        self.film4 = FiLM2d(age_in=age_in, channels=planes_list[3]*Block.expansion, hidden=film_hidden)

    def _make_layer(
        self,
        block,
        planes: int,
        blocks: int,
        stride: int,
        dilation: int,
        use_eca: bool,
        drop_path_rate: float,
        dp_idx_start: int,
        total_blocks: int,
        norm_layer=nn.BatchNorm1d,
    ) -> nn.Sequential:
        layers = []
        inplanes = self.inplanes
        for i in range(blocks):
            s = stride if i == 0 else 1
            d = dilation
            # Linearly increase stochastic depth in deeper blocks.
            dp = drop_path_rate * (dp_idx_start + i) / (total_blocks - 1) if drop_path_rate > 0 and total_blocks > 1 else 0.0
            layers.append(block(inplanes, planes, stride=s, dilation=d, use_eca=use_eca, norm_layer=norm_layer, drop_path=dp))
            inplanes = planes * block.expansion
            self.inplanes = inplanes
        return nn.Sequential(*layers)

    def forward(self, x12: Tensor, age: Tensor) -> Tensor:
        """
        x12: (B,12,1024), age: (B,2)
        return: (B, c_out, 256)
        """
        x = self.stem(x12)   # (B, stem, 512)

        x = self.stage1(x)
        _check(x, "stage1")
        x = self.film1(x, age)
        _check(x, "film1")

        x = self.stage2(x)
        _check(x, "stage2")
        x = self.film2(x, age)
        _check(x, "film2")

        x = self.stage3(x)
        _check(x, "stage3")
        x = self.film3(x, age)
        _check(x, "film3")

        x = self.stage4(x)
        _check(x, "stage4")
        x = self.film4(x, age)
        _check(x, "film4")

        # x = self.aspp(x)

        x = self.proj_out(x)
        _check(x, "proj_out")
        return x


# Dilated bottleneck residual block with fixed input/output width.
class BottleneckBlock1D(nn.Module):
    def __init__(
        self,
        in_ch: int = 32,
        bottleneck_ch: int = 64,
        dilation: int = 2,
        dropout: float = 0.0,
        use_eca: bool = True,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, bottleneck_ch, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm1d(bottleneck_ch)

        self.conv2 = nn.Conv1d(
            bottleneck_ch, bottleneck_ch,
            kernel_size=3, padding=dilation, dilation=dilation, bias=False
        )
        self.bn2   = nn.BatchNorm1d(bottleneck_ch)

        self.conv3 = nn.Conv1d(bottleneck_ch, in_ch, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm1d(in_ch)

        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.eca = ECABlock1D() if use_eca else nn.Identity()

        # Optional layer scale stabilizes deep stacks.
        self.gamma = nn.Parameter(torch.ones(1, in_ch, 1) * 1.0)

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        out = self.dropout(out)

        out = self.eca(out)
        out = identity + self.gamma * out
        return F.relu(out, inplace=True)

# ---- Deep single-lead branch with output shape (B, 64, 256) ----
class FeatureNetworkHiResDeep(nn.Module):
    """
    Input: x1 (B, 1, 1024), age/sex features (B, 2).
    Output: (B, 64, 256), combining signal and demographic branches.
    """
    def __init__(
        self,
        age_dim: int = 32,
        num_blocks: int = 8,
        dilations: Optional[Sequence[int]] = None,
        bottleneck_ch: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Two pooling stages reduce 1024 samples to 256.
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=2, dilation=2, bias=False)
        self.bn1   = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(16)
        self.pool  = nn.MaxPool1d(2, 2)                      # 1024 -> 512

        self.block1 = BottleneckBlock1D(in_ch=16, bottleneck_ch=32, dilation=2)
        self.pool1  = nn.MaxPool1d(2, 2)                      # 512 -> 256

        # Expand to the branch width.
        self.proj32 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # Keep temporal resolution fixed through the bottleneck stack.
        if dilations is None:
            # Cycle dilation rates to cover multiple temporal scales.
            base = [2, 4, 6, 8, 10, 12, 14, 16]
            dilations = base[:num_blocks] if num_blocks <= len(base) else (base * ((num_blocks + len(base)-1)//len(base)))[:num_blocks]
        self.blocks = nn.ModuleList([
            BottleneckBlock1D(
                in_ch=32,
                bottleneck_ch=bottleneck_ch,
                dilation=d,
                dropout=dropout,
                use_eca=True,
            ) for d in dilations
        ])

        # Demographic branch.
        self.age_mlp = nn.Sequential(
            nn.Linear(2, age_dim),
            nn.ReLU(inplace=True)
        )
        self.age_dim = age_dim

    def forward(self, x1: Tensor, age: Tensor) -> Tensor:
        # stem
        x = F.relu(self.bn1(self.conv1(x1)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        x = self.pool(x)             # -> (B,16,512)

        x = self.block1(x)
        x = self.pool1(x)            # -> (B,16,256)

        x = self.proj32(x)           # -> (B,32,256)

        # Deep stack at fixed temporal resolution.
        for blk in self.blocks:
            x = blk(x)

        # Broadcast demographic features across time.
        B, C, T = x.shape
        age_feat = self.age_mlp(age).unsqueeze(-1).expand(B, self.age_dim, T)  # (B,age_dim,256) = (B,32,256)

        return torch.cat([x, age_feat], dim=1)  # (B, 32+32, 256) = (B, 64, 256)


# ------------------------- Backbone for Cross-Attention -------------------------
class ECGBackboneForXAttn(nn.Module):
    """
    Return a (B, 512, 256) feature map for cross-attention.

    Twelve gated single-lead branches are fused with a full-lead branch.
    """
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([FeatureNetworkHiResDeep(age_dim=32) for _ in range(12)])
        self.branch_gate = nn.Linear(64, 1, bias=False)

        self.full = XResNet1D101_HiRes(
                    c_out=256,
                    stem_channels=32,
                    base_planes=32,
                    block_layers=(3,4,23,3),
                    use_eca=True,
                    age_in=2,
                    film_hidden=64,
                    drop_path_rate=0.1
                )

        self.fuse = nn.Sequential(
            nn.Conv1d(768 + 256, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(8),  # (B, 512, 8)
            nn.Flatten(),  # (B, 4096)
            nn.Dropout(0.3),
            nn.Linear(4096, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2)
        )

    def forward(self, x12: Tensor, age: Tensor, return_features: bool = False) -> Tensor:
        # 12 single-lead branches
        branch_feats = []
        for i in range(12):
            fi = self.branches[i](x12[:, i:i+1, :], age)   # (B,64,256)
            gate = torch.sigmoid(self.branch_gate(fi.mean(dim=-1)))  # (B,1)
            fi = fi * gate.unsqueeze(-1)
            branch_feats.append(fi)
        merge = torch.cat(branch_feats, dim=1)             # (B,768,256)

        full = self.full(x12, age)                         # (B,256,T)

        fused = self.fuse(torch.cat([full, merge], dim=1)) # (B,512,T)
        logits = self.classifier(fused)

        if return_features:
            return fused, logits
        return logits


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
