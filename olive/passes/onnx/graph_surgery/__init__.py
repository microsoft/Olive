# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Built-in surgeons, registered on import for the GraphSurgeries pass."""

from olive.passes.onnx.graph_surgery.activations import FuseBiasGelu, FuseGelu
from olive.passes.onnx.graph_surgery.attention import (
    AttentionToGroupQueryAttention,
    BlockDiagonalAttentionToPackedMHA,
    PackQKVForGroupQueryAttention,
    RemoveUnusedGQACacheOutputs,
    SeparateGroupQueryAttentionRoPE,
    UnpackGroupQueryAttentionQKV,
)
from olive.passes.onnx.graph_surgery.base import ProtoSurgeon, RewriteRuleSurgeon, Surgeon
from olive.passes.onnx.graph_surgery.lowering import (
    ClipToMinMax,
    CompressToMaskedWhere,
    DecomposeAttention,
    DecomposeOnnxRotaryEmbedding,
    Rank4RMSNormToRank3,
    ReplaceValueWithConstant,
    StaticEmptyKV,
    TensorScatterToScatterND,
)
from olive.passes.onnx.graph_surgery.moe import FuseBlockQuantizedMoE, FuseDenseMoEToQMoE, MoEGraphSurgeryError
from olive.passes.onnx.graph_surgery.normalization import (
    FuseLayerNormalization,
    FuseSkipLayerNormalization,
    FuseSkipRMSNormalization,
)

__all__ = [
    "AttentionToGroupQueryAttention",
    "BlockDiagonalAttentionToPackedMHA",
    "ClipToMinMax",
    "CompressToMaskedWhere",
    "DecomposeAttention",
    "DecomposeOnnxRotaryEmbedding",
    "FuseBiasGelu",
    "FuseBlockQuantizedMoE",
    "FuseDenseMoEToQMoE",
    "FuseGelu",
    "FuseLayerNormalization",
    "FuseSkipLayerNormalization",
    "FuseSkipRMSNormalization",
    "MoEGraphSurgeryError",
    "PackQKVForGroupQueryAttention",
    "ProtoSurgeon",
    "Rank4RMSNormToRank3",
    "ReplaceValueWithConstant",
    "RemoveUnusedGQACacheOutputs",
    "RewriteRuleSurgeon",
    "SeparateGroupQueryAttentionRoPE",
    "StaticEmptyKV",
    "Surgeon",
    "TensorScatterToScatterND",
    "UnpackGroupQueryAttentionQKV",
]
