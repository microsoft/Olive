# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import logging
from contextlib import ExitStack, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Callable, Optional, Union

import torch
from torch import nn
from transformers import PretrainedConfig

from olive.common.hf.io_config.io_resolver import resolve_alias
from olive.common.utils import find_first_matched_value, get_attr, replace_submodules, set_attr

if TYPE_CHECKING:
    from transformers import PreTrainedModel

logger = logging.getLogger(__name__)

# ruff: noqa: RUF012


# TODO(jambayk): consider always returning the name of the submodule
def get_submodules(
    module: nn.Module,
    mapping: dict,
    key: str,
    return_name: bool = False,
    return_name_prefix: str = "",
    fail_on_not_found: bool = True,
):
    names = mapping.get(key, mapping["default"])

    if isinstance(names, str):
        submodules = get_attr(module, names, fail_on_not_found=fail_on_not_found)
        names = f"{return_name_prefix}{names}"
    else:
        submodules = [get_attr(module, name, fail_on_not_found=fail_on_not_found) for name in names]
        names = [f"{return_name_prefix}{name}" for name in names]

    return submodules if not return_name else (submodules, names)


class UnpackedQKV(nn.Module):
    """Unpacks the QKV projection matrix into separate projections."""

    def __init__(self, qkv: nn.Module, num_attn_heads: int, num_key_value_heads: int, head_dim: int):
        super().__init__()
        q_size = num_attn_heads * head_dim
        kv_size = num_key_value_heads * head_dim

        def create_proj(start, end):
            proj = nn.Linear(q_size, end - start)
            proj.weight = nn.Parameter(qkv.weight[start:end], requires_grad=qkv.weight.requires_grad)
            proj.bias = (
                None if qkv.bias is None else nn.Parameter(qkv.bias[start:end], requires_grad=qkv.bias.requires_grad)
            )
            return proj

        self.q_proj = create_proj(0, q_size)
        self.k_proj = create_proj(q_size, q_size + kv_size)
        self.v_proj = create_proj(q_size + kv_size, q_size + 2 * kv_size)

    def forward(self, hidden_states):
        return torch.cat([self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1)

    @torch.no_grad()
    def create_packed(self) -> nn.Linear:
        """Repacks the QKV projections into a single projection matrix."""
        qkv = nn.Linear(
            self.q_proj.in_features + self.k_proj.in_features + self.v_proj.in_features,
            self.q_proj.out_features,
        )
        qkv.weight = nn.Parameter(
            torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0),
            requires_grad=self.q_proj.weight.requires_grad,
        )
        qkv.bias = (
            None
            if self.q_proj.bias is None
            else nn.Parameter(
                torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
                requires_grad=self.q_proj.bias.requires_grad,
            )
        )
        return qkv


class LayerWrapper:
    """Wrapper for transformer layer block."""

    FIRST_LAYER_NORM = {
        "default": "input_layernorm",
        "gpt2": "ln_1",
        "lfm2": "operator_norm",
        "opt": "self_attn_layer_norm",
        "qwen": "ln_1",
    }
    SECOND_LAYER_NORM = {
        "default": "post_attention_layernorm",
        "gemma2": "pre_feedforward_layernorm",
        "gpt2": "ln_2",
        "lfm2": "ffn_norm",
        "opt": "final_layer_norm",
        "qwen": "ln_2",
    }
    ATTENTION = {"default": "self_attn", "bloom": "self_attention", "gpt2": "attn", "qwen": "attn"}
    ATTENTION_INPUTS = {
        "default": ["q_proj", "k_proj", "v_proj"],
        "bloom": ["query_key_value"],
        "gpt2": ["c_attn"],
        "phi3": ["qkv_proj"],
        "qwen": ["c_attn"],
    }
    ATTENTION_OUTPUTS = {
        "default": ["o_proj"],
        "bloom": ["dense"],
        "gpt2": ["c_proj"],
        "lfm2": ["out_proj"],
        "opt": ["out_proj"],
        "qwen": ["c_proj"],
    }
    # ``granitemoe``/``jamba`` keep their (MoE or dense) feed-forward block under a
    # non-``mlp`` attribute:
    #   * ``GraniteMoeDecoderLayer.block_sparse_moe = GraniteMoeMoE(config)``
    #   * ``Jamba{Attention,Mamba}DecoderLayer.feed_forward = JambaSparseMoeBlock(...)``
    #     or ``JambaMLP(...)`` -- Jamba interleaves MoE and dense layers, so the dense
    #     ones simply resolve to a block without ``.experts``/``.router`` and
    #     ``get_experts()``/``get_router()`` return ``None``.
    MLP = {
        "default": "mlp",
        "granitemoe": "block_sparse_moe",
        "jamba": "feed_forward",
        "lfm2": "feed_forward",
        "opt": "",
    }
    MLP_INPUTS = {
        "default": ["gate_proj", "up_proj"],
        "bloom": ["dense_h_to_4h"],
        "gpt2": ["c_fc"],
        "lfm2": ["w1", "w3"],
        "opt": ["fc1"],
        "phi3": ["gate_up_proj"],
        "qwen": ["w1", "w2"],
    }
    MLP_OUTPUTS = {
        "default": ["down_proj"],
        "bloom": ["dense_4h_to_h"],
        "gpt2": ["c_proj"],
        "lfm2": ["w2"],
        "opt": ["fc2"],
        "qwen": ["c_proj"],
    }
    # MoE-block conventions. These are resolved relative to ``self.mlp``
    # (i.e., the layer's MLP attribute) because every modern HF MoE
    # transformer block lives at ``layer.mlp``.
    #
    # ``EXPERTS`` is the experts sub-module:
    #   - For fused-3D MoEs (Mixtral, Qwen3-MoE, GPT-OSS) it owns 3D
    #     ``nn.Parameter`` tensors such as ``gate_up_proj`` of shape
    #     ``(num_experts, ...)``.
    #   - For ``ModuleList(Expert)`` MoEs (PhiMoE, DeepSeek-V3, classic
    #     Mixtral) it is the ``ModuleList`` whose children are the
    #     per-expert ``nn.Module`` blocks (each with their own
    #     ``nn.Linear``s).
    #
    # ``ROUTER`` is the routing module ("gate" in most, "router" in
    # GPT-OSS). It is usually an ``nn.Linear`` (or a small custom module
    # containing one) and should typically be kept in full precision.
    EXPERTS = {
        "default": "experts",
    }
    # Direct semantic output/down parameter on explicitly supported fused-experts
    # implementations. There is intentionally no default: consumers of this mapping need
    # proof that the architecture stores the output projection directly on ``experts`` as
    # a K-last 3D tensor, rather than guessing from an attribute name.
    EXPERT_OUTPUTS = {
        "qwen3_moe": "down_proj",
        # Both the composite and native text model types are mapped explicitly because
        # model-type resolution can preserve either form.
        "qwen3_5_moe": "down_proj",
        "qwen3_5_moe_text": "down_proj",
    }
    #
    # Router attribute names verified against transformers 5.14.1:
    #   * ``gate``   -- qwen2_moe, qwen3_moe, mixtral, deepseek_v3, olmoe (the default)
    #   * ``router`` -- gpt_oss, phimoe, granitemoe, jamba. Note that Jamba's router is a
    #     bare ``nn.Linear`` (not a wrapped router module), so it would otherwise be swept
    #     into the ordinary 2D quantization walk; ``iter_quant_targets`` excludes every
    #     resolved router of an MoE layer by identity.
    ROUTER = {
        "default": "gate",
        "gpt_oss": "router",
        "granitemoe": "router",
        "jamba": "router",
        "phimoe": "router",
    }
    # ``SHARED_EXPERT_GATE`` is the sigmoid gate that scales a layer's always-active shared
    # expert branch (``F.sigmoid(self.shared_expert_gate(x)) * shared_expert_output``), used
    # alongside a normal top-k ``ROUTER`` by qwen2_moe, qwen3_5_moe, qwen3_next, and
    # qwen3_omni_moe. Like the router, it directly controls how much the shared expert
    # contributes and is a single-row ``nn.Linear`` (out_features=1) -- quantizing it to a
    # handful of bits is both undesirable (routing-like signal) and disproportionately lossy
    # (one output row). Resolved (when present) purely so ``iter_quant_targets`` can exclude
    # it, the same way it excludes ``ROUTER``.
    SHARED_EXPERT_GATE = {
        "default": "shared_expert_gate",
    }
    # ``MAMBA`` is a decoder layer's state-space-model (SSM) sub-module, when present --
    # e.g. Jamba interleaves ``JambaMambaDecoderLayer`` (has ``.mamba``) with
    # ``JambaAttentionDecoderLayer`` (has ``.self_attn`` instead). A Mamba block's
    # ``nn.Linear`` projections (``in_proj``/``x_proj``/``dt_proj``/``out_proj``) feed a
    # state-space recursion rather than a plain matmul, so they were never intentionally
    # supported by the generic 2D quantization walk -- resolved (when present) purely so
    # ``iter_quant_targets`` can exclude them, the same way it excludes routers.
    #
    # ``qwen3_5_moe``/``qwen3_5_moe_text`` interleave full attention with GatedDeltaNet
    # linear-attention layers under ``.linear_attn`` instead of ``.mamba``.
    MAMBA = {
        "default": "mamba",
        "qwen3_5_moe": "linear_attn",
        "qwen3_5_moe_text": "linear_attn",
    }

    def __init__(self, layer: nn.Module, model_type: str):
        # TODO(jambayk): use _layer and property to get the layer?
        self.layer = layer
        self.model_type = model_type

        # Use fail_on_not_found=False to support hybrid architectures (e.g., Qwen3.5, LFM2)
        # where some layers lack standard self-attention (linear attention or conv layers)
        self.attn, self.attn_name = get_submodules(
            layer, self.ATTENTION, self.model_type, return_name=True, fail_on_not_found=False
        )
        self.mlp, self.mlp_name = get_submodules(layer, self.MLP, self.model_type, return_name=True)

    def get_first_layer_norm(self, return_name: bool = True):
        return get_submodules(self.layer, self.FIRST_LAYER_NORM, self.model_type, return_name=return_name)

    def get_second_layer_norm(self, return_name: bool = True):
        return get_submodules(self.layer, self.SECOND_LAYER_NORM, self.model_type, return_name=return_name)

    def get_attention_inputs(self, return_name: bool = True, partial_ok: bool = False):
        """Return the attention input projections of this layer.

        Args:
            return_name: Whether to also return the resolved module names.
            partial_ok: When ``False`` (the default) every projection named in
                ``ATTENTION_INPUTS`` must exist, otherwise an ``AttributeError`` is raised.
                This keeps the returned list positional, which callers such as
                ``olive.passes.pytorch.rotate`` rely on (they identify ``v_proj`` by index).
                When ``True`` missing projections are dropped from the returned list, which
                is only correct for callers that treat the list as an unordered set --
                e.g. selective mixed precision's QKV score grouping. DeepSeek-V3's MLA
                exposes ``q_proj`` / ``kv_a_proj_with_mqa`` / ``kv_b_proj``, so
                ``k_proj``/``v_proj`` are absent. Those extra projections are still
                quantized by the generic ``nn.Linear`` walk.

        """
        if self.attn is None:
            return ([], []) if return_name else []
        attention_inputs, names = get_submodules(
            self.attn,
            self.ATTENTION_INPUTS,
            self.model_type,
            return_name=True,
            return_name_prefix=f"{self.attn_name}.",
            fail_on_not_found=not partial_ok,
        )
        if partial_ok:
            keep = [i for i, module in enumerate(attention_inputs) if module is not None]
            attention_inputs = [attention_inputs[i] for i in keep]
            names = [names[i] for i in keep]
        if attention_inputs and isinstance(attention_inputs[0], UnpackedQKV):
            names = [f"{names[0]}.{part}" for part in ["q_proj", "k_proj", "v_proj"]]
            attention_inputs = [attention_inputs[0].q_proj, attention_inputs[0].k_proj, attention_inputs[0].v_proj]
        return attention_inputs if not return_name else (attention_inputs, names)

    def get_attention_outputs(self, return_name: bool = True):
        if self.attn is None:
            return ([], []) if return_name else []
        return get_submodules(
            self.attn,
            self.ATTENTION_OUTPUTS,
            self.model_type,
            return_name=return_name,
            return_name_prefix=f"{self.attn_name}.",
        )

    def get_mlp_inputs(self, return_name: bool = True, partial_ok: bool = False):
        return self._get_mlp_projections(self.MLP_INPUTS, return_name, partial_ok)

    def get_mlp_outputs(self, return_name: bool = True, partial_ok: bool = False):
        return self._get_mlp_projections(self.MLP_OUTPUTS, return_name, partial_ok)

    def _get_mlp_projections(self, mapping: dict, return_name: bool, partial_ok: bool):
        """Resolve the MLP projections named in ``mapping``.

        By default every mapped projection must exist. ``partial_ok=True`` drops missing
        projections for MoE-aware callers that intentionally handle layers without a single
        dense MLP path.
        """
        modules, names = get_submodules(
            self.mlp,
            mapping,
            self.model_type,
            return_name=True,
            return_name_prefix=f"{self.mlp_name}.",
            fail_on_not_found=not partial_ok,
        )
        if partial_ok:
            keep = [i for i, module in enumerate(modules) if module is not None]
            modules = [modules[i] for i in keep]
            names = [names[i] for i in keep]
        return modules if not return_name else (modules, names)

    def get_experts(self, return_name: bool = True):
        """Return the experts sub-module of this layer (or ``None`` if not MoE).

        The experts sub-module is the parent of every per-expert weight
        (fused 3D ``nn.Parameter``s, or a ``ModuleList`` of per-expert
        ``nn.Module``s). The caller can use the returned module to (a)
        collect ids of every ``nn.Module`` under the experts subtree
        (for the ``moe=False`` skip set) and (b) iterate the
        ``nn.Parameter``s to quantize when ``moe=True``.

        Returns ``None`` (and an empty name when ``return_name=True``)
        for layers without an experts sub-module.
        """
        if self.mlp is None:
            return (None, "") if return_name else None
        module = get_submodules(self.mlp, self.EXPERTS, self.model_type, return_name=False, fail_on_not_found=False)
        if module is None:
            return (None, "") if return_name else None
        name = f"{self.mlp_name}.{self.EXPERTS.get(self.model_type, self.EXPERTS['default'])}"
        return (module, name) if return_name else module

    def get_expert_output(self, return_name: bool = True):
        """Return the supported fused experts' direct 3D output/down parameter.

        Unlike the general ``get_experts`` accessor, this semantic accessor is deliberately
        fail-closed. It only recognizes architectures whose fused output parameter topology
        has been verified, and it rejects per-expert modules and indirect/non-3D parameters.
        The returned name is local to the experts owner; callers that need a canonical model
        name must resolve ``(id(experts), parameter_name)`` through ``iter_quant_targets``.
        """
        parameter_name = self.EXPERT_OUTPUTS.get(self.model_type)
        if parameter_name is None:
            raise ValueError(
                "Selective mixed precision does not recognize a fused expert output projection "
                f"for model_type='{self.model_type}'."
            )

        experts = self.get_experts(return_name=False)
        if experts is None:
            raise ValueError("The layer has no resolved experts module.")
        if isinstance(experts, nn.ModuleList):
            raise ValueError(
                "Selective mixed precision requires a fused experts module with a direct 3D "
                "output projection; per-expert ModuleList topology is unsupported."
            )

        parameter = dict(experts.named_parameters(recurse=False)).get(parameter_name)
        if not isinstance(parameter, nn.Parameter):
            raise ValueError(
                f"Experts output projection '{parameter_name}' must be a direct nn.Parameter "
                "on the fused experts module."
            )
        if parameter.dim() != 3:
            raise ValueError(f"Experts output projection '{parameter_name}' must be 3D, got {parameter.dim()}D.")
        return parameter if not return_name else (parameter, parameter_name)

    def get_router(self, return_name: bool = True):
        """Return the router sub-module of this layer (or ``None`` if not MoE).

        Routers are typically small modules (e.g., a single
        ``nn.Linear``) and should usually be kept in full precision.
        Olive does not quantize routers automatically — this accessor is
        used by callers that want to skip the router via
        ``modules_to_not_convert``.
        """
        if self.mlp is None:
            return (None, "") if return_name else None
        module = get_submodules(self.mlp, self.ROUTER, self.model_type, return_name=False, fail_on_not_found=False)
        if module is None:
            return (None, "") if return_name else None
        name = f"{self.mlp_name}.{self.ROUTER.get(self.model_type, self.ROUTER['default'])}"
        return (module, name) if return_name else module

    def get_shared_expert_gate(self, return_name: bool = True):
        """Return this layer's shared-expert gate sub-module (or ``None`` if not present).

        See ``SHARED_EXPERT_GATE``'s docstring for why this is excluded from quantization the
        same way ``ROUTER`` is.
        """
        if self.mlp is None:
            return (None, "") if return_name else None
        module = get_submodules(
            self.mlp, self.SHARED_EXPERT_GATE, self.model_type, return_name=False, fail_on_not_found=False
        )
        if module is None:
            return (None, "") if return_name else None
        name = f"{self.mlp_name}.{self.SHARED_EXPERT_GATE.get(self.model_type, self.SHARED_EXPERT_GATE['default'])}"
        return (module, name) if return_name else module

    def get_mamba(self, return_name: bool = True):
        """Return this layer's Mamba/SSM sub-module (or ``None`` for a non-Mamba layer).

        Resolved relative to ``self.layer`` (not ``self.mlp``, unlike ``EXPERTS``/``ROUTER``):
        a Mamba block is a sibling of the MLP/attention block, not nested inside either.
        Used by ``iter_quant_targets`` to exclude the block's projections from the generic
        2D quantization walk -- see ``MAMBA``'s docstring for why.
        """
        module = get_submodules(self.layer, self.MAMBA, self.model_type, return_name=False, fail_on_not_found=False)
        if module is None:
            return (None, "") if return_name else None
        name = self.MAMBA.get(self.model_type, self.MAMBA["default"])
        return (module, name) if return_name else module


class ModelWrapper:
    """Wrapper for transformer model."""

    # Model-type specific mappings (cannot use aliases)
    MAX_LENGTH = {
        "default": "max_position_embeddings",
        "gpt2": "n_positions",
        "gptj": "n_positions",
        "qwen": "seq_length",
    }
    EMBEDDINGS = {
        "default": ["model.embed_tokens"],
        "bloom": ["transformer.word_embeddings", "transformer.word_embeddings_layernorm"],
        "falcon": ["transformer.word_embeddings"],
        "gpt2": ["transformer.wte", "transformer.wpe"],
        "gpt_neox": ["gpt_neox.embed_in"],
        "gptj": ["transformer.wte"],
        "gemma4": ["model.language_model.embed_tokens"],
        "opt": ["model.decoder.embed_tokens", "model.decoder.embed_positions"],
        "qwen": ["transformer.wte"],
        "qwen3_vl_text": ["embed_tokens"],
        # VL checkpoint: decoder lives under ``model.language_model`` alongside
        # ``model.visual``, rather than directly under ``model`` -- see ``LAYERS`` below.
        # Flat text-only ``qwen3_5_moe`` configs are routed to ``qwen3_5_moe_text`` instead.
        "qwen3_5_moe": ["model.language_model.embed_tokens"],
    }
    # in newer transformers versions, there is one rotary embedding per model
    ROTARY_EMBEDDING = {
        "default": "model.rotary_emb",
        "falcon": "transformer.rotary_emb",
        "gpt_neox": "gpt_neox.rotary_emb",
        "gemma4": "model.language_model.rotary_emb",
        "qwen": "transformer.rotary_emb",
        "qwen3_vl_text": "rotary_emb",
        "qwen3_5_moe": "model.language_model.rotary_emb",
    }
    LM_HEAD = {"default": "lm_head"}
    PRE_HEAD_LAYERNORM = {
        "default": "model.norm",
        "gpt2": "transformer.ln_f",
        "gemma4": "model.language_model.norm",
        "lfm2": "model.embedding_norm",
        "qwen": "transformer.ln_f",
        "qwen3_vl_text": "norm",
        "qwen3_5_moe": "model.language_model.norm",
    }
    LAYERS = {
        "default": "model.layers",
        "bloom": "transformer.h",
        "falcon": "transformer.h",
        "gpt2": "transformer.h",
        "gpt_neox": "gpt_neox.layers",
        "gptj": "transformer.h",
        "gemma4": "model.language_model.layers",
        "opt": "model.decoder.layers",
        "qwen": "transformer.h",
        "qwen3_vl_text": "layers",
        # ``Qwen3_5MoeForConditionalGeneration`` (VL) nests the decoder under
        # ``model.language_model`` next to ``model.visual`` (the vision tower). Flat text-only
        # ``qwen3_5_moe`` checkpoints report the same ``model_type`` but use the default
        # ``model.layers`` layout -- they are routed to ``qwen3_5_moe_text`` by
        # ``_resolve_model_type`` (see ``TEXT_ONLY_MODEL_TYPES``), so this entry only applies
        # to configs that actually carry a ``vision_config``.
        "qwen3_5_moe": "model.language_model.layers",
    }
    # Some ``model_type``s are shared by a composite (vision-language) checkpoint and a flat
    # text-only checkpoint. ``qwen3_5_moe`` is one: ``Qwen3_5MoeForConditionalGeneration``
    # nests the decoder under ``model.language_model`` (next to ``model.visual``), while
    # text-only ``Qwen3_5MoeForCausalLM`` checkpoints keep the flat ``model.layers`` layout
    # even though their config still reports ``model_type == "qwen3_5_moe"``. Mobius
    # disambiguates the two exactly this way -- ``config.vision_config is None`` means
    # text-only -- so a text-only config is normalized to the ``*_text`` model_type, which has
    # no entries in the module-path mappings above and therefore uses the flat "default"
    # paths. Maps ``VL model_type -> text-only model_type``.
    TEXT_ONLY_MODEL_TYPES = {"qwen3_5_moe": "qwen3_5_moe_text"}
    _QWEN35_MOE = {"qwen3_5_moe", "qwen3_5_moe_text"}

    def __init__(self, config: Union[PretrainedConfig, dict]):
        self.config = config if isinstance(config, PretrainedConfig) else PretrainedConfig.from_dict(config)
        self.model_type = self._resolve_model_type(self.config)

        # model attributes (using unified aliases from defaults.yaml)
        self.hidden_size = resolve_alias(self.config, "hidden_size")
        self.num_attention_heads = resolve_alias(self.config, "num_attention_heads")
        self.num_key_value_heads = resolve_alias(self.config, "num_kv_heads") or self.num_attention_heads
        self.head_dim = resolve_alias(self.config, "head_dim") or self.hidden_size // self.num_attention_heads
        self.num_hidden_layers = resolve_alias(self.config, "num_layers")
        # MAX_LENGTH uses model_type-based mapping, not aliases
        self.max_length = find_first_matched_value(self.config, self.MAX_LENGTH)

        self._model = None
        self._layer_wrappers = None
        self.olive_root_model: Optional[nn.Module] = None
        self.olive_component_path: Optional[str] = None
        self.olive_component_role: Optional[str] = None
        self.olive_originally_tied_embeddings = False
        self.olive_deferred_shared_weights: list = []

    @classmethod
    def _resolve_model_type(cls, config: PretrainedConfig) -> Union[str, None]:
        """Return the model_type used to look up module paths in the mappings above.

        Normalizes a flat text-only checkpoint whose ``model_type`` is shared with a composite
        VL architecture to the corresponding text-only ``model_type`` -- see
        ``TEXT_ONLY_MODEL_TYPES``.
        """
        model_type = getattr(config, "model_type", None)
        if model_type in cls.TEXT_ONLY_MODEL_TYPES and getattr(config, "vision_config", None) is None:
            text_only_model_type = cls.TEXT_ONLY_MODEL_TYPES[model_type]
            logger.debug(
                "Config for model_type %r has no vision_config; treating it as the text-only %r layout.",
                model_type,
                text_only_model_type,
            )
            return text_only_model_type
        return model_type

    @property
    def model(self) -> "PreTrainedModel":
        if self._model is None:
            raise ValueError("Model is not set. Please set the model using set_model method.")

        return self._model

    def set_model(self, model: "PreTrainedModel", initialize_layer_wrappers: bool = True):
        self._model = model
        self._layer_wrappers = (
            [LayerWrapper(layer, self.model_type) for layer in self.get_layers(False)]
            if initialize_layer_wrappers
            else []
        )

    def get_embeds(self, return_name: bool = True):
        return get_submodules(self.model, self.EMBEDDINGS, self.model_type, return_name=return_name)

    def get_rotary_embed(self, return_name: bool = True):
        return get_submodules(
            self.model, self.ROTARY_EMBEDDING, self.model_type, return_name=return_name, fail_on_not_found=False
        )

    def get_lm_head(self, return_name: bool = True):
        return get_submodules(self.model, self.LM_HEAD, self.model_type, return_name=return_name)

    def get_pre_head_layernorm(self, return_name: bool = True):
        return get_submodules(self.model, self.PRE_HEAD_LAYERNORM, self.model_type, return_name=return_name)

    def get_layers(self, return_name: bool = True):
        return get_submodules(self.model, self.LAYERS, self.model_type, return_name=return_name)

    def get_layer_wrappers(self):
        if self._layer_wrappers is None:
            raise ValueError("Layer wrappers are not set. Please set the model using set_model method.")

        return self._layer_wrappers

    def get_pre_layer_modules(self) -> list[nn.Module]:
        modules = list(self.get_embeds(return_name=False))
        rotary = self.get_rotary_embed(return_name=False)
        if rotary is not None:
            modules.append(rotary)
        if self.model_type in {"gemma4", "gemma4_text"} and self.config.get_text_config().hidden_size_per_layer_input:
            backbone = get_attr(self.model, self.get_layers()[1].rpartition(".")[0])
            modules.extend(
                [
                    backbone.embed_tokens_per_layer,
                    backbone.per_layer_model_projection,
                    backbone.per_layer_projection_norm,
                ]
            )
        return modules

    def get_layerwise_capture_module(self) -> nn.Module:
        """Stop before the first decoder, or just after the pass-through blocks for hybrid Qwen."""
        if self.model_type in self._QWEN35_MOE:
            return self.get_pre_head_layernorm(return_name=False)
        return self.get_layers(return_name=False)[0]

    @contextmanager
    def _capture_qwen35_moe_inputs(self):
        """Let the native text model dispatch its causal and recurrent masks without running the experts."""
        layers = self.get_layers(return_name=False)
        # Hooks on a pass-through block or the stop point could change the initial hidden states.
        for module in (*layers, self.get_layerwise_capture_module()):
            # PyTorch has no public hook-enumeration API.
            # pylint: disable-next=protected-access
            if module._forward_hooks or module._forward_pre_hooks or hasattr(module, "_hf_hook"):
                raise ValueError("Qwen3.5 MoE calibration does not support hooked decoder layers or final norm.")

        captured = {}

        def disable_cache(_module, args, kwargs):
            if kwargs.get("past_key_values") is not None or kwargs.get("cache") is not None:
                raise ValueError("Qwen3.5 MoE calibration requires cache and past_key_values to be None.")
            captured["_olive_layer_inputs"] = []
            return args, {**kwargs, "use_cache": False}

        def capture(index, hidden_states, *args, **kwargs):
            # Qwen builds masks and rotary embeddings once, before the decoder loop. Each
            # block returns a single tensor, so the initial states can pass through unchanged.
            inputs = captured["_olive_layer_inputs"]
            if index != len(inputs):
                raise RuntimeError("Qwen3.5 MoE calibration requires decoder layers to run once in order.")
            inputs.append((args, kwargs))
            return hidden_states

        with ExitStack() as stack:
            stack.callback(self.model.register_forward_pre_hook(disable_cache, with_kwargs=True).remove)
            for index, layer in enumerate(layers):
                if "forward" in layer.__dict__:
                    stack.callback(setattr, layer, "forward", layer.forward)
                else:
                    stack.callback(delattr, layer, "forward")
                layer.forward = partial(capture, index)
            yield captured

    @contextmanager
    def capture_layerwise_inputs(self):
        """Collect model-specific decoder inputs for each calibration sample."""
        if self.model_type in self._QWEN35_MOE:
            with self._capture_qwen35_moe_inputs() as captured:
                yield captured
            return

        captured = {}
        if self.model_type not in {"gemma4", "gemma4_text"}:
            yield captured
            return

        backbone = get_attr(self.model, self.get_layers()[1].rpartition(".")[0])

        def capture_mask(_module, args, kwargs):
            captured.clear()
            captured["_olive_attention_masks"] = kwargs.get("attention_mask")
            captured["_olive_position_embeddings"] = {}
            kwargs["use_cache"] = False
            return args, kwargs

        def capture_rotary(_module, args, output):
            captured["_olive_position_embeddings"][args[2]] = output

        with ExitStack() as stack:
            hook = backbone.register_forward_pre_hook(capture_mask, with_kwargs=True)
            stack.callback(hook.remove)
            hook = backbone.rotary_emb.register_forward_hook(capture_rotary)
            stack.callback(hook.remove)
            if backbone.config.hidden_size_per_layer_input:
                project = backbone.project_per_layer_inputs
                had_instance_method = "project_per_layer_inputs" in backbone.__dict__

                def capture_ple(*args, **kwargs):
                    output = project(*args, **kwargs)
                    captured["_olive_per_layer_inputs"] = output
                    return output

                def restore_project():
                    if had_instance_method:
                        backbone.project_per_layer_inputs = project
                    else:
                        del backbone.project_per_layer_inputs

                stack.callback(restore_project)
                backbone.project_per_layer_inputs = capture_ple
            yield captured

    def prepare_layerwise_inputs(
        self, layer_idx: int, hidden_states: torch.Tensor, args: tuple, kwargs: dict
    ) -> tuple[tuple, dict]:
        """Select layer-specific inputs while preserving each sample's shared state."""
        if self.model_type in self._QWEN35_MOE:
            inputs = kwargs["_olive_layer_inputs"]
            if len(inputs) != self.num_hidden_layers:
                raise RuntimeError("Qwen3.5 MoE calibration did not capture every decoder layer.")
            return inputs[layer_idx]

        if self.model_type not in {"gemma4", "gemma4_text"}:
            return args, kwargs

        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        masks = kwargs["_olive_attention_masks"]
        if not isinstance(masks, dict):
            mask_kwargs = {
                "config": self.config.get_text_config(),
                "inputs_embeds": hidden_states,
                "attention_mask": masks,
                "past_key_values": None,
                "position_ids": kwargs["position_ids"],
            }
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }
            kwargs["_olive_attention_masks"] = masks

        layer_type = self.config.get_text_config().layer_types[layer_idx]
        prepared = {key: value for key, value in kwargs.items() if not key.startswith("_olive_")}
        prepared["attention_mask"] = masks[layer_type]
        prepared["position_embeddings"] = kwargs["_olive_position_embeddings"][layer_type]
        if "_olive_per_layer_inputs" in kwargs:
            per_layer_input = kwargs["_olive_per_layer_inputs"][:, :, layer_idx, :]
            args = (per_layer_input,)
            prepared.pop("per_layer_input", None)
        return args, prepared

    def maybe_untie_word_embeddings(self):
        """Untie the word embeddings if they are tied."""
        if getattr(self.config, "tie_word_embeddings", False):
            self.config.tie_word_embeddings = False
            self.model.config.tie_word_embeddings = False
            if self.model_type in {"gemma4", "gemma4_text"}:
                self.model.config.get_text_config().tie_word_embeddings = False

            self.get_lm_head(False).weight = nn.Parameter(self.get_embeds(False)[0].weight.clone().detach())
            logger.debug("Untied word embeddings.")

    def maybe_unpack_qkv(self):
        """Unpack the QKV projection matrix into separate projections for models like phi3."""
        for layer_wrapper in self.get_layer_wrappers():
            if layer_wrapper.attn is None:
                continue
            attn_inputs, attn_input_names = layer_wrapper.get_attention_inputs()

            if len(attn_inputs) != 1 or not isinstance(attn_inputs[0], nn.Linear):
                return

            set_attr(
                layer_wrapper.layer,
                attn_input_names[0],
                UnpackedQKV(
                    attn_inputs[0],
                    self.num_attention_heads,
                    self.num_key_value_heads,
                    self.head_dim,
                ),
            )

    def save_model(self, output_model_path: str, replacements: list[tuple[nn.Module, Callable]] = None):
        """Save the model to the output_model_path with the specified replacements.

        :param output_model_path: Path to save the model.
        :param replacements: List of replacements to apply before saving the model. Each replacement is a tuple of
            (submodule_type, replacement_fn). The replacement_fn should take the submodule as input and return the
            replacement module.
        """
        replacements = replacements or []
        # unpack qkv before saving
        replacements.append([UnpackedQKV, lambda module: module.create_packed()])

        for submodule_type, replacement_fn in replacements:
            logger.debug("Replacing %s with %s", submodule_type, replacement_fn)
            replace_submodules(self.model, submodule_type, replacement_fn)

        self.model.save_pretrained(output_model_path)

    @classmethod
    def from_model(cls, model: "PreTrainedModel") -> "ModelWrapper":
        model_wrapper = cls(model.config)
        model_wrapper.set_model(model)
        return model_wrapper
