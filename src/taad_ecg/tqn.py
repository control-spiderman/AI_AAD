"""Text-query network used by TAAD-ECG inference."""

import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(num_layers)]
        )
        self.norm = norm

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        target_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        target_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        output = target
        attention = None
        for layer in self.layers:
            output, attention = layer(
                output,
                memory,
                target_mask=target_mask,
                memory_mask=memory_mask,
                target_key_padding_mask=target_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output, attention


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        target_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        target_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        normalized = self.norm1(target)
        self_attended, _ = self.self_attn(
            normalized,
            normalized,
            value=normalized,
            attn_mask=target_mask,
            key_padding_mask=target_key_padding_mask,
        )
        target = target + self.dropout1(self_attended)

        normalized = self.norm2(target)
        cross_attended, attention = self.multihead_attn(
            query=normalized,
            key=memory,
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        target = target + self.dropout2(cross_attended)

        normalized = self.norm3(target)
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(normalized))))
        target = target + self.dropout3(feedforward)
        return target, attention


class TQNModel(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        class_num: int = 2,
        num_layers: int = 12,
    ):
        super().__init__()
        self.d_model = embed_dim
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        decoder_layer = TransformerDecoderLayer(embed_dim, 4, 1024, 0.1)
        self.decoder_norm = nn.LayerNorm(embed_dim)
        self.decoder = TransformerDecoder(decoder_layer, num_layers, self.decoder_norm)
        self.dropout_feas = nn.Dropout(0.1)
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, class_num),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.MultiheadAttention):
            module.in_proj_weight.data.normal_(mean=0.0, std=0.02)
            module.out_proj.weight.data.normal_(mean=0.0, std=0.02)

    def forward(
        self,
        ecg_features: Tensor,
        text_features: Tensor,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        batch_size = ecg_features.shape[0]
        memory = ecg_features.transpose(0, 1)
        target = text_features.unsqueeze(1).repeat(1, batch_size, 1)
        memory = self.decoder_norm(memory)
        target = self.decoder_norm(target)
        features, attention = self.decoder(target, memory)
        output = self.mlp_head(self.dropout_feas(features).transpose(0, 1))
        if return_attention:
            return output, attention
        return output

