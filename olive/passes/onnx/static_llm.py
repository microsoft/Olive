# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import json
import logging
from copy import deepcopy
from pathlib import Path

import onnx
import onnx_ir as ir

from olive.hardware import Device
from olive.hardware.accelerator import AcceleratorSpec
from olive.hardware.constants import ExecutionProvider
from olive.model import CompositeModelHandler, ONNXModelHandler
from olive.passes import Pass
from olive.passes.onnx.common import (
    add_version_metadata_to_model_proto,
    fix_dim_params,
    process_llm_pipeline,
    resave_model,
    update_llm_pipeline_genai_config_gpu,
)
from olive.passes.pass_config import BasePassConfig, PassConfigParam

logger = logging.getLogger(__name__)


def _ir_io_shape(value: ir.Value) -> list:
    """Return the shape of an IR value as a list of ints (static dims) and strings (symbolic dims)."""
    if value.shape is None:
        return None
    return [dim.value if isinstance(dim, ir.SymbolicDim) else dim for dim in value.shape]


def _proto_io_shape(model_proto: onnx.ModelProto, name: str) -> list:
    """Return the shape of a graph input/output as a list of ints and symbolic dim names."""
    for value_info in list(model_proto.graph.input) + list(model_proto.graph.output):
        if value_info.name == name:
            return [dim.dim_param if dim.dim_param else dim.dim_value for dim in value_info.type.tensor_type.shape.dim]
    return None


def _get_transformer_dim_source(inputs: list[ir.Value]) -> ir.Value:
    """Select the rank-3 hidden-state input that carries batch and sequence dimensions."""
    for name in ("inputs_embeds", "hidden_states"):
        value = next((value for value in inputs if value.name == name), None)
        if value is not None and value.shape is not None and len(value.shape) == 3:
            return value

    value = next((value for value in inputs if value.shape is not None and len(value.shape) == 3), None)
    if value is None:
        raise ValueError("Transformer component must have a rank-3 hidden-state input.")
    return value


class StaticLLM(Pass):
    """Convert a dynamic shaped LLM into a static shaped LLM.

    Expects a CompositeModelHandler with at least 3 components: embeddings, transformer layers, and lm_head.
    transformer layers can be split into multiple components. Each transformer layers component produces two
    new components:
        - context model (sequence length = context_length)
        - iterator model (sequence length = 1)
    embeddings and lm_head keep their original shapes.

    Models whose embedding lookup is a separate artifact outside the optimization pipeline enter at
    "inputs_embeds" and have no embeddings component. Such models are also supported and require at least 2
    components: transformer layers and lm_head. An embeddings-only first component must accept
    "input_ids", produce a rank-3 embedding, and contain no attention or transformer normalization work.

    The output model has an attribute "llm_pipeline" that contains the mapping of the components with keys:
        - embeddings: name of the embeddings model. Omitted when the input model has no embeddings component.
        - context: list of context model names
        - iterator: list of iterator model names
        - lm_head: name of the lm_head model
    """

    _accepts_composite_model = True

    @classmethod
    def _default_config(cls, accelerator_spec: AcceleratorSpec) -> dict[str, PassConfigParam]:
        return {
            "batch_size": PassConfigParam(
                type_=int,
                default_value=1,
                description="Batch size of the model.",
            ),
            "context_length": PassConfigParam(
                type_=int,
                default_value=64,
                description="Input length of the context model.",
            ),
            "prefill_decode_models": PassConfigParam(
                type_=bool,
                default_value=True,
                description=("To generate prefill and decode models. Specifically for QNN GPU"),
            ),
            "group_session_options": PassConfigParam(
                type_=dict,
                description=(
                    "Session options for the context and iterator models. Only used for models with genai_config."
                ),
            ),
        }

    def _run_for_config(self, model, config: type[BasePassConfig], output_model_path: str):
        if (
            self.accelerator_spec.execution_provider == ExecutionProvider.QNNExecutionProvider
            and self.accelerator_spec.accelerator_type == Device.GPU
        ):
            assert isinstance(model, ONNXModelHandler), "StaticLLM (qnn-gpu) requires a single ONNXModelHandler."
            return self._run_qnn_gpu(model, config, output_model_path)

        else:
            return self._run_generic(model, config, output_model_path)

    def _run_generic(self, model: CompositeModelHandler, config: type[BasePassConfig], output_model_path: str):
        assert isinstance(model, CompositeModelHandler), "StaticLLM pass only supports CompositeModelHandler"
        model_components = list(model.model_components)
        assert all(isinstance(m, ONNXModelHandler) for m in model_components), "All components must be ONNXModelHandler"

        first_model = ir.from_proto(onnx.load(model_components[0].model_path, load_external_data=False))
        transformer_ops = {
            "Attention",
            "GroupQueryAttention",
            "MultiHeadAttention",
            "LayerNormalization",
            "SimplifiedLayerNormalization",
            "SkipLayerNormalization",
            "SkipSimplifiedLayerNormalization",
            "RMSNormalization",
        }
        # A decoder may accept input_ids too; only skip an embeddings-only component.
        has_embeddings = (
            any(value.name == "input_ids" for value in first_model.graph.inputs)
            and any(value.shape is not None and len(value.shape) == 3 for value in first_model.graph.outputs)
            and not any(value.name in ("inputs_embeds", "hidden_states") for value in first_model.graph.inputs)
            and not any(node.op_type in transformer_ops for node in first_model.graph.all_nodes())
        )
        transformer_idx = 1 if has_embeddings else 0

        if has_embeddings:
            assert len(model_components) >= 3, (
                "There should be at least 3 components in the model: embedding, transformer, and lm_head."
            )
        else:
            assert len(model_components) >= 2, (
                "There should be at least 2 components in the model: transformer and lm_head."
            )

        # only gqa models are supported for now
        transformer_model = (
            first_model
            if transformer_idx == 0
            else ir.from_proto(onnx.load(model_components[transformer_idx].model_path, load_external_data=False))
        )
        assert any(node.op_type == "GroupQueryAttention" for node in transformer_model.graph.all_nodes()), (
            "Only GQA models are supported for now."
        )

        # get dimension params from the embeddings model when present, else from the first transformer component.
        # the latter keeps the params consistent with the components that actually get shape-fixed.
        if has_embeddings:
            dim_source_model, dim_source_name = first_model, "input_ids"
            dim_source = dim_source_model.graph.inputs[
                [value.name for value in dim_source_model.graph.inputs].index(dim_source_name)
            ]
        else:
            dim_source = _get_transformer_dim_source(list(transformer_model.graph.inputs))
        batch_size, sequence_length = _ir_io_shape(dim_source)[:2]
        assert isinstance(batch_size, str), "Batch size must be a symbolic dimension"
        assert isinstance(sequence_length, str), "Sequence length must be a symbolic dimension"

        output_model_path = Path(output_model_path).with_suffix("")

        # mapping from params to fixed values
        param_mapping_dict = {
            "context": {
                batch_size: config.batch_size,
                sequence_length: config.context_length,
            },
            "iterator": {batch_size: config.batch_size, sequence_length: 1},
        }

        # update the param mapping with the new shapes from the embeddings model. without an embeddings
        # component the mapping is seeded from the transformer itself and enriched as each component is fixed.
        if has_embeddings:
            for param_mapping in param_mapping_dict.values():
                self.fix_shape(
                    onnx.load(model_components[0].model_path, load_external_data=False),
                    param_mapping,
                )

        def process_context_iterator(component_models, llm_pipeline, output_dir):
            new_groups = {
                "context": {},
                "iterator": {},
            }
            is_split = len(llm_pipeline["context"]) > 1
            for idx, component_name in enumerate(llm_pipeline["context"]):
                suffix = f"_{idx}" if is_split else ""

                # resave the model with external data
                intermediate_model_path = output_dir / f"transformer{suffix}.onnx"
                resave_model(
                    component_models[component_name].model_path, intermediate_model_path, force_external_data=True
                )

                for key, param_mapping in param_mapping_dict.items():
                    new_component_name = f"{key}{suffix}"

                    component_proto = onnx.load(intermediate_model_path, load_external_data=False)
                    self.fix_shape(component_proto, param_mapping)

                    # save the model with fixed shapes
                    component_model_path = output_dir / f"{new_component_name}.onnx"
                    # Add olive version to metadata
                    add_version_metadata_to_model_proto(component_proto)
                    onnx.save_model(component_proto, component_model_path)
                    new_groups[key][new_component_name] = ONNXModelHandler(
                        model_path=output_dir, onnx_file_name=component_model_path.name
                    )

                # delete the intermediate model
                intermediate_model_path.unlink()

            return new_groups

        # need to update the genai_config with the new pipeline
        # only support GQA model with "past_seq_len" and "total_seq_len" inputs for now
        # ort-genai only supports static shaped models with sliding window with assumptions about
        # the model and kv-cache ios
        decoder_config_extra = {
            "inputs": {
                "past_sequence_length": "past_seq_len",
                "total_sequence_length": "total_seq_len",
            },
            "sliding_window": {
                "window_size": config.context_length,
                "pad_value": 0,
                "alignment": "left",
                "slide_key_value_cache": False,
            },
        }
        # dummy pipeline to get the context and iterator models
        component_names = list(model.model_component_names)
        pipeline = {
            "context": component_names[transformer_idx:-1],
            "iterator": component_names[transformer_idx:-1],
            "lm_head": component_names[-1],
        }
        if has_embeddings:
            pipeline["embeddings"] = component_names[0]

        return process_llm_pipeline(
            model,
            pipeline,
            process_context_iterator,
            output_model_path,
            decoder_config_extra=decoder_config_extra,
            group_session_options=config.group_session_options,
        )

    def _run_qnn_gpu(self, model: ONNXModelHandler, config: type[BasePassConfig], output_model_path: Path):
        """QNN_GPU path: generate one or more static ONNX models for different context lengths.

        - If config.prefill_decode_models is false: generate single model.
        - If config.prefill_decode_models is true: generate multiple models (prefill/arN and decode/ar1) and return
          CompositeModelHandler.
        """
        output_model_dir = Path(output_model_path).with_suffix("")
        model_path = Path(model.model_path)

        # --- Step 1: Load model (handle both single and external data) ---
        try:
            base_model_proto = onnx.load(model_path, load_external_data=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load ONNX model: {e}") from e

        # --- Step 2: Fix symbolic dimensions ---
        input_names = {value.name for value in base_model_proto.graph.input}
        shape_source = next(
            (name for name in ("input_ids", "inputs_embeds", "hidden_states") if name in input_names), None
        )
        if shape_source is None:
            raise ValueError("StaticLLM requires input_ids, inputs_embeds, or hidden_states to determine input length.")
        batch_size, sequence_length = _proto_io_shape(base_model_proto, shape_source)[:2]
        if not (isinstance(batch_size, str) and isinstance(sequence_length, str)):
            raise ValueError("Input dimensions must be symbolic before static shape fixing.")

        prefill_decode_models = getattr(config, "prefill_decode_models", True)

        if not prefill_decode_models:
            # Single model mode
            ctx_lengths_list = [int(config.context_length)]
        else:
            # Composite model mode → AR1 + AR-N
            n = int(config.context_length)
            ctx_lengths_list = [n, 1]

        multiple = len(ctx_lengths_list) > 1

        generated_handlers: dict[int, ONNXModelHandler] = {}
        generated_names: dict[int, str] = {}

        for ctx_len in ctx_lengths_list:
            # --- Clone base model proto for this variant ---
            model_proto = onnx.ModelProto()
            model_proto.CopyFrom(base_model_proto)

            # --- Step 3: Fix symbolic dimensions for this context length ---
            param_mapping = {batch_size: config.batch_size, sequence_length: ctx_len}

            # As of onnxruntime-genai 0.15, the ModelBuilder pass uses "kv_cache_dim"
            # instead of a concrete dim in the KV cache shapes. Fix this dim with the
            # head size defined in genai_config.json.
            if model.model_attributes is not None:
                additional_files = model.model_attributes.get("additional_files") or []
                genai_config_path = None
                for file_path in additional_files:
                    if Path(file_path).name == "genai_config.json":
                        genai_config_path = file_path
                        break

                if genai_config_path:
                    with open(genai_config_path) as f:
                        genai_config = json.load(f)

                    head_size = genai_config["model"]["decoder"]["head_size"]
                    param_mapping["kv_cache_dim"] = head_size

            self.fix_shape(model_proto, param_mapping)

            add_version_metadata_to_model_proto(model_proto)

            # --- Step 4: Save as external-data ONNX ---
            # single model: "model", composite: "prefill" (AR-N) or "decode" (AR-1)
            if not multiple:
                logical_name = "model"
            elif ctx_len == 1:
                logical_name = "decode"
            else:
                logical_name = "prefill"
            onnx_file_name = f"{logical_name}.onnx"
            output_model_file = Path(output_model_dir) / onnx_file_name
            # share a single external-data file.
            external_data_file = Path(output_model_dir) / "model.onnx.data"

            output_model_dir.mkdir(parents=True, exist_ok=True)
            external_data_file.unlink(missing_ok=True)
            onnx.save(
                model_proto,
                str(output_model_file),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=external_data_file.name,
                convert_attribute=False,
            )

            # Build handler for this static model
            new_model_attributes = deepcopy(model.model_attributes) or {}
            handler = ONNXModelHandler(
                model_path=output_model_dir,
                onnx_file_name=output_model_file.name,
                model_attributes=new_model_attributes,
            )

            # Store handler + logical component name
            generated_handlers[ctx_len] = handler
            generated_names[ctx_len] = logical_name

        # --- Step 5: Update genai_config.json ---
        # For single model: pipeline with one component.
        # For multiple models: pipeline with multiple components (composite).
        if not multiple:
            # Single context length
            ctx_len = ctx_lengths_list[0]
            handler = generated_handlers[ctx_len]

            decoder_config_extra = {
                "inputs": {
                    "past_sequence_length": "past_seq_len",
                    "total_sequence_length": "total_seq_len",
                },
                "sliding_window": {
                    "window_size": ctx_len,
                    "pad_value": 0,
                    "alignment": "left",
                    "slide_key_value_cache": False,
                },
            }

            return update_llm_pipeline_genai_config_gpu(
                model=handler,
                output_model_dir=output_model_dir,
                decoder_config_extra=decoder_config_extra,
                composite_components=None,
            )

        # Multiple context lengths -> wrap in CompositeModelHandler and create composite pipeline
        components = []
        component_names = []

        for ctx_len, handler in generated_handlers.items():
            components.append(handler)
            component_names.append(generated_names[ctx_len])

        new_model_attributes = deepcopy(model.model_attributes) or {}
        # prefill and decode components share a single external-data file (model.onnx.data);
        # tell OliveCache.save_model to preserve that shared name instead of renaming it after
        # whichever component is copied first.
        new_model_attributes["keep_shared_external_data_names"] = True

        composite = CompositeModelHandler(
            model_components=components, model_component_names=component_names, model_attributes=new_model_attributes
        )

        # Build per-component sliding_window config keyed by name
        composite_decoder_extra = {
            "inputs": {
                "past_sequence_length": "past_seq_len",
                "total_sequence_length": "total_seq_len",
            },
            "sliding_window": {
                "window_size": max(ctx_lengths_list),
                "pad_value": 0,
                "alignment": "left",
                "slide_key_value_cache": False,
            },
        }

        return update_llm_pipeline_genai_config_gpu(
            model=composite,
            output_model_dir=output_model_dir,
            decoder_config_extra=composite_decoder_extra,
            composite_components=list(zip(component_names, components)),
        )

    @staticmethod
    def fix_shape(model_proto: onnx.ModelProto, param_mapping: dict[str, int]):
        """Fix the shape of the model based on the param mapping.

        :param model_path: Path to the model.
        :param param_mapping: Mapping from params to fixed values. This gets updated with the output shapes of the new
            model.
        """
        original_shapes = {}
        for output in model_proto.graph.output:
            original_shapes[output.name] = _proto_io_shape(model_proto, output.name)

        # fix dim params
        fix_dim_params(model_proto, param_mapping.keys(), param_mapping.values())

        # update the param mapping with the new shapes
        for output_name, original_shape in original_shapes.items():
            new_shape = _proto_io_shape(model_proto, output_name)

            for old_dim, new_dim in zip(original_shape, new_shape):
                if isinstance(old_dim, str) and isinstance(new_dim, int):
                    if old_dim in param_mapping:
                        assert param_mapping[old_dim] == new_dim, (
                            f"Param {old_dim} already exists with different value. Something is wrong."
                        )
                    param_mapping[old_dim] = new_dim
