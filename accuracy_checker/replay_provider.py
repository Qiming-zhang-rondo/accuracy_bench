"""
ReplayProvider: 为 V2 LocalPatchRunner 提供单层 replay handle。

复用 V1 的模型骨架创建、分片加载、position_embeddings 逻辑。
只提供 get_layer_handle() 和 forward_ref/quant() 接口，不关心 patch 细节。

Usage:
    provider = ReplayProvider(ref_model_path, quant_model_path)
    handle = provider.get_layer_handle(layer_idx=2, device="npu:0", quant_device="npu:1")
    ref_out = handle.forward_ref(hidden)
    quant_out = handle.forward_quant(hidden)
    handle.cleanup()
    provider.close()
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

import logging

from accuracy_checker.text_adapters import K31, V41, bind_kimi_experts, text_adapter, validate_pair
from accuracy_checker.model_loader import (
    ShardWeightReader,
    build_weight_index,
    create_model_skeleton,
    is_quantized_model,
    is_compressed_tensors_model,
    native_quant_description,
    load_layer_weights_indexed,
    move_layers_to_device,
    unload_layers_to_meta,
    _initialize_rotary_modules,
)
from accuracy_checker.utils import (
    get_decoder_layers,
    get_rotary_emb_module,
    normalize_quant_desc_values,
)
from accuracy_checker.model_structure import (
    build_replay_attention_mask,
    get_layer_state_kwarg,
    get_text_config,
    has_indexed_routed_experts,
    is_iquest_q1_layer,
    is_kimi_k3_layer,
    validate_iquest_pair_configs,
)

logger = logging.getLogger(__name__)


class ReplayProvider:
    """
    管理 ref/quant 两个模型的 skeleton、weight_index、quant_desc。

    职责:
      1. 创建两个模型的 skeleton（meta device）
      2. 构建 weight_index 和 ShardWeightReader
      3. 解析量化描述（quant_model_description.json）
      4. 提供 get_layer_handle() 创建 LayerReplayHandle
    """

    def __init__(
        self,
        ref_model_path: str,
        quant_model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        verbose: bool = True,
    ):
        self.ref_model_path = ref_model_path
        self.quant_model_path = quant_model_path
        self.dtype = dtype
        self.verbose = verbose

        if verbose:
            logger.info("[ReplayProvider] Creating model skeletons...")
        from .deepseek_v4_blockwise import install_deepseek_v4_blockwise_runtime
        install_deepseek_v4_blockwise_runtime()

        from .model_loader import _read_raw_model_config
        validate_pair(_read_raw_model_config(ref_model_path), _read_raw_model_config(quant_model_path))
        # --- ref skeleton ---
        self.ref_model = create_model_skeleton(ref_model_path, dtype, verbose)
        self.ref_model.eval()
        _initialize_rotary_modules(self.ref_model)

        # --- quant skeleton ---
        self.quant_model = create_model_skeleton(quant_model_path, dtype, verbose)
        self.quant_model.eval()
        _initialize_rotary_modules(self.quant_model)
        from .qwen4_exp import validate_ple_pair_configs
        validate_ple_pair_configs(self.ref_model.config, self.quant_model.config)
        validate_iquest_pair_configs(self.ref_model.config, self.quant_model.config)

        # --- weight index ---
        self.ref_weight_map = build_weight_index(ref_model_path)
        self.quant_weight_map = build_weight_index(quant_model_path)

        # --- ShardWeightReader ---
        self.ref_reader = ShardWeightReader(ref_model_path, self.ref_weight_map)
        self.quant_reader = ShardWeightReader(quant_model_path, self.quant_weight_map)

        # --- per-checkpoint quant descriptions ---
        # The reference is not necessarily BF16.  GLM-5.3 reference weights
        # are native FP8, so reusing the target W4/W8 descriptor for both
        # sides corrupts expert shape inference during L2 replay.
        self.ref_quant_desc = self._load_quant_desc(ref_model_path)
        if self.ref_quant_desc is None:
            self.ref_quant_desc = native_quant_description(ref_model_path)
        self.quant_desc = self._load_quant_desc(quant_model_path)
        if self.quant_desc is None:
            self.quant_desc = native_quant_description(quant_model_path)
        self.is_quant = is_quantized_model(quant_model_path)
        self.is_ct = is_compressed_tensors_model(quant_model_path)

        # --- ref is_quant ---
        self.ref_is_quant = is_quantized_model(ref_model_path)
        self.ref_is_ct = is_compressed_tensors_model(ref_model_path)

        # --- 获取 decoder layers 引用 ---
        self.ref_layers = get_decoder_layers(self.ref_model)
        self.quant_layers = get_decoder_layers(self.quant_model)
        self.num_layers = len(self.ref_layers)

        # --- rotary_emb modules (用于生成 position_embeddings) ---
        self.ref_rotary = get_rotary_emb_module(self.ref_model)
        self.quant_rotary = get_rotary_emb_module(self.quant_model)

        if verbose:
            logger.info(f"[ReplayProvider] Model has {self.num_layers} layers")
            logger.info(f"[ReplayProvider] ref_rotary: {self.ref_rotary is not None}")
            logger.info(f"[ReplayProvider] quant_rotary: {self.quant_rotary is not None}")
            logger.info(
                "[ReplayProvider] ref is_quant=%s is_ct=%s quant_desc=%s",
                self.ref_is_quant,
                self.ref_is_ct,
                self._quant_desc_source(self.ref_quant_desc),
            )
            logger.info(f"[ReplayProvider] quant is_quant={self.is_quant} is_ct={self.is_ct}")

    def _load_quant_desc(self, model_path: str) -> Optional[dict]:
        """加载 quant_model_description.json（msmodelslim 量化描述）"""
        import os
        desc_path = os.path.join(model_path, "quant_model_description.json")
        if os.path.exists(desc_path):
            import json
            with open(desc_path) as f:
                return normalize_quant_desc_values(json.load(f))
        return None

    def install_activation_quant(self, layer_idx, ref_device, quant_device, quant_type, backend, group_size):
        """Install the L1 activation path for a materialized IQuest layer."""
        layer = self.quant_layers[layer_idx]
        from .layer1_block_compare import ShardedBlockComparator
        from .iquest_l2_activation import install_iquest_streaming_experts
        from .model_structure import get_moe_module

        if (not is_iquest_q1_layer(layer) and get_moe_module(layer)[1] is not None
                and text_adapter(getattr(self.quant_model, "config", None)) != K31):
            raise NotImplementedError("L2 activation QDQ for non-IQuest routed experts is not yet supported")

        comparator = ShardedBlockComparator(
            self.ref_model_path, self.quant_model_path, tokenizer=None,
            quant_device=quant_device, dtype=self.dtype, compare_mode="grouped_dual",
            activation_quant=True, activation_quant_type=quant_type,
            activation_quant_backend=backend, activation_quant_group_size=group_size,
            verbose=self.verbose,
        )
        comparator._quant_quant_desc = self.quant_desc
        restores = []
        try:
            comparator._register_quant_activation_hooks(self.quant_model, [layer_idx])
            if text_adapter(getattr(self.quant_model, "config", None)) == K31 and hasattr(layer, "block_sparse_moe"):
                moe = layer.block_sparse_moe
                prev_forward = moe.forward
                bind_kimi_experts(comparator, layer, layer_idx, self.quant_reader, self.quant_desc,
                                  self.is_quant, self.is_ct, quant_device, activation=True)
                restores.append(lambda: setattr(moe, "forward", prev_forward))
            for layer_model, reader, desc, device, is_quant, is_ct, apply_qdq in (
                (self.ref_layers[layer_idx], self.ref_reader, self.ref_quant_desc, ref_device, self.ref_is_quant, self.ref_is_ct, False),
                (layer, self.quant_reader, self.quant_desc, quant_device, self.is_quant, self.is_ct, True),
            ):
                if not is_iquest_q1_layer(layer_model) or not hasattr(layer_model.mlp, "experts"):
                    continue
                prefix = comparator._resolve_expert_prefix(reader, layer_idx, "mlp")
                restores.append(install_iquest_streaming_experts(
                    layer_model.mlp, comparator, reader, prefix, desc,
                    device, is_quant, is_ct, apply_qdq,
                ))
        except Exception:
            comparator._clear_activation_quant_hooks()
            for restore in reversed(restores):
                restore()
            raise

        def cleanup():
            comparator._clear_activation_quant_hooks()
            for restore in reversed(restores):
                restore()

        return cleanup

    @staticmethod
    def _quant_desc_source(quant_desc: Optional[dict]) -> str:
        if not quant_desc:
            return "none"
        if quant_desc.get("__acc_native_fp8__") == "FP8_E4M3":
            return "native_fp8"
        if "__acc_deepseek_v4_fp4__" in quant_desc:
            return "native_deepseek_v4"
        return "quant_model_description"

    def get_layer_handle(
        self,
        layer_idx: int,
        device: str = "npu:0",
        quant_device: Optional[str] = None,
        prompt: Optional[str] = None,
        ref_prefix_layers: Optional[List[int]] = None,
        ref_hidden_override: Optional[torch.Tensor] = None,
        quant_hidden_override: Optional[torch.Tensor] = None,
        ref_layer_state_override: Optional[torch.Tensor] = None,
        quant_layer_state_override: Optional[torch.Tensor] = None,
        input_ids_override: Optional[torch.Tensor] = None,
        stream_iquest_experts: bool = False,
    ) -> "LayerReplayHandle":
        """
        获取目标层的 replay handle。

        Args:
            layer_idx: 目标层索引
            device: ref 模型设备
            quant_device: quant 模型设备（None = 与 ref 同设备）
            prompt: 输入文本（如果为 None，使用随机 dummy hidden_states）
            ref_prefix_layers: 如果提供，逐层 forward ref 的 prefix 层得到真实输入
            ref_hidden_override: 直接提供 ref hidden_states（如从 V1 L1 cache 加载）
            quant_hidden_override: 直接提供 quant hidden_states（如从 V1 L1 cache 加载）
                提供 override 时，prompt/ref_prefix_layers 被忽略。

        Returns:
            LayerReplayHandle
        """
        if quant_device is None:
            quant_device = device

        adapter = text_adapter(getattr(getattr(self, "ref_model", None), "config", None))
        if adapter and (ref_hidden_override is None or quant_hidden_override is None
                        or input_ids_override is None):
            raise ValueError(f"{adapter} L2 需要相同输入的 L1 缓存及完整 token IDs")
        for side, layer in (
            ("reference", self.ref_layers[layer_idx]),
            ("quantized", self.quant_layers[layer_idx]),
        ):
            if adapter != K31 and is_kimi_k3_layer(layer) and has_indexed_routed_experts(layer):
                raise NotImplementedError(
                    "Kimi K3 L2 replay cannot materialize the official ModuleList "
                    f"experts for the {side} layer. Run L1 with "
                    "--compare_mode grouped_dual; L2 needs a streaming-expert "
                    "replay implementation or a packed internal model."
                )

        if self.verbose:
            logger.info(f"  [get_layer_handle] Layer {layer_idx}: ref={device}, quant={quant_device}")

        # 加载 embed_tokens 权重（两个模型各加载一次）
        if not adapter and not (stream_iquest_experts and ref_hidden_override is not None and quant_hidden_override is not None):
            self._load_embed_tokens(
                self.ref_model, self.ref_model_path, device,
                self.ref_weight_map, self.ref_reader,
                self.ref_is_quant, self.ref_is_ct,
                self.ref_quant_desc,
            )
            self._load_embed_tokens(
                self.quant_model, self.quant_model_path, quant_device,
                self.quant_weight_map, self.quant_reader,
                self.is_quant, self.is_ct,
                self.quant_desc,
            )

        if stream_iquest_experts:
            from .layer1_block_compare import ShardedBlockComparator
            if not is_iquest_q1_layer(self.quant_layers[layer_idx]):
                raise NotImplementedError("streaming L2 activation replay supports IQuest-Q1 only")
            comparator = ShardedBlockComparator(
                self.ref_model_path, self.quant_model_path, tokenizer=None,
                dtype=self.dtype, verbose=False,
            )
            comparator._materialize_and_replace_experts(self.ref_model, self.quant_model, [layer_idx])

        # 加载目标层权重
        self._load_layer_weights(
            self.ref_model, self.ref_model_path, [layer_idx], device,
            self.ref_weight_map, self.ref_reader,
            self.ref_is_quant, self.ref_is_ct,
            self.ref_quant_desc,
            skip_routed_experts=stream_iquest_experts,
        )
        self._load_layer_weights(
            self.quant_model, self.quant_model_path, [layer_idx], quant_device,
            self.quant_weight_map, self.quant_reader,
            self.is_quant, self.is_ct,
            self.quant_desc,
            skip_routed_experts=stream_iquest_experts,
        )

        if adapter == K31:
            from .layer1_block_compare import ShardedBlockComparator
            stream = ShardedBlockComparator(
                self.ref_model_path, self.quant_model_path, tokenizer=None,
                dtype=self.dtype, compare_mode="grouped_dual", verbose=False)
            bind_kimi_experts(stream, self.ref_layers[layer_idx], layer_idx, self.ref_reader,
                              self.ref_quant_desc, self.ref_is_quant, self.ref_is_ct, device)
            bind_kimi_experts(stream, self.quant_layers[layer_idx], layer_idx, self.quant_reader,
                              self.quant_desc, self.is_quant, self.is_ct, quant_device)

        # 获取 hidden_states
        if ref_hidden_override is not None and quant_hidden_override is not None:
            # 从外部提供 hidden_states（如 V1 L1 cache）
            ref_hidden = ref_hidden_override
            quant_hidden = quant_hidden_override
        elif ref_prefix_layers:
            # 逐层 forward ref prefix 层得到真实 hidden
            if prompt is None:
                raise ValueError("ref_prefix_layers requires a prompt")
            ref_hidden, _, _ = self._prepare_from_prompt(prompt, device, quant_device)
            ref_hidden, ref_layer_state_override = self._forward_prefix(
                ref_hidden, ref_prefix_layers, device)
            quant_hidden = ref_hidden.to(quant_device)
            quant_layer_state_override = (
                ref_layer_state_override.to(quant_device)
                if ref_layer_state_override is not None else None
            )
            # prefix forward 后目标层可能被 clear_others 清掉，重新加载
            self._load_layer_weights(
                self.ref_model, self.ref_model_path, [layer_idx], device,
                self.ref_weight_map, self.ref_reader,
                self.ref_is_quant, self.ref_is_ct,
                self.ref_quant_desc,
                clear_others=False,
            )
            self._load_layer_weights(
                self.quant_model, self.quant_model_path, [layer_idx], quant_device,
                self.quant_weight_map, self.quant_reader,
                self.is_quant, self.is_ct,
                self.quant_desc,
                clear_others=False,
            )
        else:
            ref_hidden, quant_hidden, _ = self._prepare_inputs(
                prompt, device, quant_device, layer_idx,
            )
            if input_ids_override is None:
                input_ids_override = getattr(self, "_last_input_ids", None)

        # 获取 ref/quant 的目标层 module
        ref_layer = self.ref_layers[layer_idx]
        quant_layer = self.quant_layers[layer_idx]
        ref_layer_kwargs = self._build_layer_kwargs(
            self.ref_model, ref_hidden.to(device), device,
            ref_layer, ref_layer_state_override, input_ids_override,
        )
        quant_layer_kwargs = self._build_layer_kwargs(
            self.quant_model, quant_hidden.to(quant_device), quant_device,
            quant_layer, quant_layer_state_override, input_ids_override,
        )

        return LayerReplayHandle(
            layer_idx=layer_idx,
            ref_layer=ref_layer,
            quant_layer=quant_layer,
            ref_model=self.ref_model,
            quant_model=self.quant_model,
            ref_hidden=ref_hidden,
            quant_hidden=quant_hidden,
            ref_layer_kwargs=ref_layer_kwargs,
            quant_layer_kwargs=quant_layer_kwargs,
            ref_device=device,
            quant_device=quant_device,
            ref_layers=self.ref_layers,
            quant_layers=self.quant_layers,
        )

    def _forward_prefix(
        self,
        hidden: torch.Tensor,
        prefix_layers: List[int],
        device: str,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward prefix layers one-by-one (load→forward→unload) to avoid OOM.

        Supports GLM-5 DSA: decoder layer forward returns (hidden, topk_indices),
        topk_indices is passed to the next layer as prev_topk_indices.
        """
        h = hidden
        layer_state = None
        for pl in prefix_layers:
            # Load only this single layer
            load_layer_weights_indexed(
                self.ref_model, self.ref_model_path, layers=[pl],
                device=device, dtype=self.dtype,
                weight_map=self.ref_weight_map, sf_reader=self.ref_reader,
                is_quant=self.ref_is_quant, is_ct=self.ref_is_ct,
                quant_desc=self.ref_quant_desc if self.ref_is_quant else None,
                use_fake_quant=False, verbose=False,
            )
            move_layers_to_device(self.ref_model, [pl], device, clear_others=False, skip_3d_experts=False)

            layer = self.ref_layers[pl]
            layer.eval()
            with torch.no_grad():
                kwargs = self._build_layer_kwargs(
                    self.ref_model, h, device, layer, layer_state,
                    input_ids=getattr(self, "_last_input_ids", None),
                )
                out = layer(h, **kwargs)
            if isinstance(out, tuple):
                h = out[0]
                layer_state = out[1] if len(out) > 1 else None
            else:
                h = out
                layer_state = None

            # Unload this layer immediately
            unload_layers_to_meta(self.ref_model, [pl])
            gc.collect()

        return h, layer_state

    def _build_layer_kwargs(
        self, model, hidden: torch.Tensor, device: str,
        layer: nn.Module, layer_state: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """构建位置参数和模型特定的跨层状态参数。"""
        from accuracy_checker.utils import get_rotary_emb_module
        if text_adapter(getattr(model, "config", None)) == V41:
            if input_ids is None or not isinstance(layer_state, dict):
                raise ValueError("DeepSeek-V4.1 L2 requires cached input_ids and per-side cross-layer state")
            return {"input_ids": input_ids.to(device), "v41_state": layer_state}
        rotary = get_rotary_emb_module(model)
        batch_size, seq_len = hidden.shape[:2]
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = None
        is_v4 = "deepseekv4" in type(layer).__name__.lower()
        if rotary is not None:
            # Qwen3.6 ForConditionalGeneration: rotary_emb 参数可能在 CPU，需要移到 device
            rotary = rotary.to(device)
            if is_v4:
                base = hidden[:, :, 0, :] if hidden.dim() == 4 else hidden
                position_embeddings = {
                    "main": rotary(base, position_ids=position_ids, layer_type="main"),
                    "compress": rotary(base, position_ids=position_ids, layer_type="compress"),
                }
            else:
                position_embeddings = rotary(hidden, position_ids)
        kwargs = {
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }
        from .qwen4_exp import is_qwen4_layer, layer_kwargs
        if is_qwen4_layer(layer):
            return layer_kwargs(layer, hidden, position_ids, position_embeddings, input_ids)
        attention_mask = build_replay_attention_mask(layer, hidden)
        if is_v4:
            if input_ids is None and getattr(getattr(layer, "mlp", None), "is_hash", False):
                raise RuntimeError(
                    "DeepSeek-V4 hash-MoE L2 replay requires a v4 L1 cache; rerun L1 to store input_ids"
                )
            if input_ids is not None:
                kwargs["input_ids"] = input_ids.to(device)
            threshold = int(os.getenv("ACC_DEEPSEEK_V4_BLOCKWISE_THRESHOLD", "8192"))
            if seq_len <= threshold:
                window = int(getattr(layer.self_attn, "sliding_window", seq_len))
                query = position_ids[:, :, None]
                key = torch.arange(seq_len, device=device).view(1, 1, -1)
                valid = (key <= query) & (key > query - window)
                attention_mask = torch.zeros(
                    batch_size, 1, seq_len, seq_len,
                    dtype=hidden.dtype, device=device,
                ).masked_fill(~valid[:, None], float("-inf"))
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        state_name = get_layer_state_kwarg(layer)
        if state_name is None:
            return kwargs
        if state_name == 'block_residual' and layer_state is None:
            layer_state = hidden.new_zeros(
                batch_size * seq_len, 0, hidden.shape[-1])
        if layer_state is not None:
            layer_state = layer_state.to(device)
        kwargs[state_name] = layer_state
        return kwargs

    def _load_embed_tokens(
        self, model, model_path, device, weight_map, reader, is_quant, is_ct,
        quant_desc,
    ):
        """加载 embed_tokens + norm + lm_head 等非层权重。

        load_layer_weights_indexed:
          layers=[]   — 只加载 embed_tokens、rotary_emb 等
          layers=[-1] — 只加载 norm、lm_head
        需要两次调用才能加载所有非层权重。
        """
        for special_layers in ([], [-1]):
            load_layer_weights_indexed(
                model, model_path, layers=special_layers,
                device=device, dtype=self.dtype,
                weight_map=weight_map, sf_reader=reader,
                is_quant=is_quant, is_ct=is_ct,
                quant_desc=quant_desc if is_quant else None,
                use_fake_quant=False, verbose=False,
            )

    def _load_layer_weights(
        self, model, model_path, layers, device, weight_map, reader, is_quant, is_ct,
        quant_desc,
        clear_others: bool = True,
        skip_routed_experts: bool = False,
    ):
        """加载指定层的权重。"""
        load_layer_weights_indexed(
            model, model_path, layers=layers,
            device=device, dtype=self.dtype,
            weight_map=weight_map, sf_reader=reader,
            is_quant=is_quant, is_ct=is_ct,
            quant_desc=quant_desc if is_quant else None,
            use_fake_quant=False, verbose=False,
            skip_routed_experts=skip_routed_experts,
        )
        # 把目标层移到 device (L2需要完整前向, 不跳过3D expert)
        move_layers_to_device(model, layers, device, clear_others=clear_others, skip_3d_experts=skip_routed_experts)

    def _prepare_inputs(
        self, prompt: Optional[str], device: str, quant_device: str, layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        准备 ref_hidden, quant_hidden, layer_kwargs。

        如果 prompt 为 None，使用随机 dummy hidden_states（只用于验证 patch 机制）。
        """
        if prompt is not None:
            return self._prepare_from_prompt(prompt, device, quant_device)
        else:
            return self._prepare_dummy(device, quant_device, layer_idx)

    def _prepare_dummy(
        self, device: str, quant_device: str, layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """用随机 dummy hidden_states，适合测试 patch 机制。"""
        # 获取 hidden_size
        sample_param = next(self.ref_layers[layer_idx].parameters())
        text_config = get_text_config(self.ref_model.config)
        if hasattr(text_config, 'hidden_size'):
            hidden_size = text_config.hidden_size
        else:
            hidden_size = sample_param.shape[-1]

        batch_size, seq_len = 1, 8
        ref_hidden = torch.randn(batch_size, seq_len, hidden_size, dtype=self.dtype, device=device)
        quant_hidden = torch.randn(batch_size, seq_len, hidden_size, dtype=self.dtype, device=quant_device)
        self._last_input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        from .qwen4_exp import expand_embedding
        ref_hidden = expand_embedding(self.ref_model, ref_hidden)
        quant_hidden = expand_embedding(self.quant_model, quant_hidden)
        text_config = get_text_config(self.ref_model.config)
        if str(getattr(text_config, "model_type", "")).lower() == "deepseek_v4":
            hc_mult = int(getattr(text_config, "hc_mult", 4))
            ref_hidden = ref_hidden.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()
            quant_hidden = quant_hidden.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()

        # 生成 position_ids + position_embeddings
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = None
        if self.ref_rotary is not None:
            position_embeddings = self.ref_rotary(ref_hidden, position_ids)

        layer_kwargs = {
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }
        return ref_hidden, quant_hidden, layer_kwargs

    def _prepare_from_prompt(
        self, prompt: str, device: str, quant_device: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        通过模型的 embed_tokens 处理 prompt，得到 hidden_states。
        复用 V1 的方式：embed_tokens(input_ids) → hidden_states。
        """
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.ref_model_path, trust_remote_code=True
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]
        self._last_input_ids = input_ids.detach().cpu()
        batch_size, seq_len = input_ids.shape

        # ref hidden — 确保 embed module 在目标 device
        ref_embed = self.ref_model.get_input_embeddings()
        ref_embed = ref_embed.to(device)
        ref_hidden = ref_embed(input_ids.to(device))

        # quant hidden
        quant_embed = self.quant_model.get_input_embeddings()
        quant_embed = quant_embed.to(quant_device)
        quant_hidden = quant_embed(input_ids.to(quant_device))
        from .qwen4_exp import expand_embedding
        ref_hidden = expand_embedding(self.ref_model, ref_hidden)
        quant_hidden = expand_embedding(self.quant_model, quant_hidden)

        text_config = get_text_config(self.ref_model.config)
        if str(getattr(text_config, "model_type", "")).lower() == "deepseek_v4":
            hc_mult = int(getattr(text_config, "hc_mult", 4))
            ref_hidden = ref_hidden.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()
            quant_hidden = quant_hidden.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()

        # position_ids + position_embeddings
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = None
        if self.ref_rotary is not None:
            position_embeddings = self.ref_rotary(ref_hidden, position_ids)

        layer_kwargs = {
            "position_embeddings": position_embeddings,
            "position_ids": position_ids,
        }
        return ref_hidden, quant_hidden, layer_kwargs

    def close(self):
        """关闭 ShardWeightReader 文件句柄。"""
        self.ref_reader.close()
        self.quant_reader.close()


@dataclass
class LayerReplayHandle:
    """
    单层 replay handle。

    管理 ref/quant 双卡 device、forward_ref/quant、cleanup。
    LocalPatchRunner 通过这个 handle 操作，不直接接触模型加载逻辑。

    属性:
        layer_idx: 目标层索引
        ref_layer: ref 目标层 module
        quant_layer: quant 目标层 module
        ref_model: ref 完整模型 skeleton
        quant_model: quant 完整模型 skeleton
        ref_hidden: ref 层输入 hidden_states
        quant_hidden: quant 层输入 hidden_states（从 V1 L1 cache 时在 rotated 空间）
        layer_kwargs: forward 额外参数（position_embeddings, position_ids）
        ref_device: ref 模型设备
        quant_device: quant 模型设备
    """
    layer_idx: int
    ref_layer: nn.Module
    quant_layer: nn.Module
    ref_model: nn.Module
    quant_model: nn.Module
    ref_hidden: torch.Tensor
    quant_hidden: torch.Tensor
    ref_layer_kwargs: Dict[str, Any] = field(default_factory=dict)
    quant_layer_kwargs: Dict[str, Any] = field(default_factory=dict)
    ref_device: str = "npu:0"
    quant_device: str = "npu:1"
    ref_layers: Optional[nn.ModuleList] = None
    quant_layers: Optional[nn.ModuleList] = None

    def __post_init__(self):
        self.ref_layer.eval()
        self.quant_layer.eval()

    def forward_ref(
        self,
        hidden: torch.Tensor,
        hooks: Optional[List[Callable]] = None,
    ) -> torch.Tensor:
        """
        ref 模型单层 forward。

        Args:
            hidden: 输入 hidden_states
            hooks: 可选的 forward hook 列表

        Returns:
            layer output (detached, CPU)
        """
        device = next(self.ref_layer.parameters()).device
        input_hidden = hidden.to(device)

        # 确保 layer_kwargs 中的 tensor 也在 ref device 上
        kwargs = {}
        for k, v in self.ref_layer_kwargs.items():
            if isinstance(v, torch.Tensor):
                kwargs[k] = v.to(device)
            elif isinstance(v, tuple) and all(isinstance(t, torch.Tensor) for t in v):
                kwargs[k] = tuple(t.to(device) for t in v)
            else:
                kwargs[k] = v

        # 注册 hooks（如果有）
        hook_handles = []
        if hooks:
            for hook_fn in hooks:
                handle = self.ref_layer.register_forward_hook(hook_fn)
                hook_handles.append(handle)

        try:
            with torch.no_grad():
                out = self.ref_layer(input_hidden, **kwargs)
            output = out[0] if isinstance(out, tuple) else out
            return output.detach().cpu()
        finally:
            for h in hook_handles:
                h.remove()

    def forward_quant(
        self,
        hidden: torch.Tensor,
        hooks: Optional[List[Callable]] = None,
    ) -> torch.Tensor:
        """
        quant 模型单层 forward。

        Args:
            hidden: 输入 hidden_states
            hooks: 可选的 forward hook 列表

        Returns:
            layer output (detached, CPU)
        """
        device = next(self.quant_layer.parameters()).device
        input_hidden = hidden.to(device)

        # 确保 layer_kwargs 中的 tensor 也在 quant device 上
        kwargs = {}
        for k, v in self.quant_layer_kwargs.items():
            if isinstance(v, torch.Tensor):
                kwargs[k] = v.to(device)
            elif isinstance(v, tuple) and all(isinstance(t, torch.Tensor) for t in v):
                kwargs[k] = tuple(t.to(device) for t in v)
            else:
                kwargs[k] = v

        hook_handles = []
        if hooks:
            for hook_fn in hooks:
                handle = self.quant_layer.register_forward_hook(hook_fn)
                hook_handles.append(handle)

        try:
            with torch.no_grad():
                out = self.quant_layer(input_hidden, **kwargs)
            output = out[0] if isinstance(out, tuple) else out
            return output.detach().cpu()
        finally:
            for h in hook_handles:
                h.remove()

    def cleanup(self):
        """释放目标层的 NPU + CPU 内存。"""
        if self.ref_layers is not None:
            unload_layers_to_meta(self.ref_model, [self.layer_idx])
        if self.quant_layers is not None:
            unload_layers_to_meta(self.quant_model, [self.layer_idx])
        gc.collect()
        if hasattr(torch, 'npu') and torch.npu.is_available():
            torch.npu.empty_cache()
