#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# from collections.abc import Iterable
# mypy: ignore-errors


from contextlib import contextmanager

import torch
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

from vllm_ascend.ascend_forward_context import _EXTRA_CTX


def _kvb_active_rows(device: torch.device) -> torch.Tensor | None:
    context = get_forward_context()
    selective = getattr(context, "kvb_selective", None)
    masks = selective["masks"] if selective is not None else None
    if not masks:
        return None

    cached = selective.get("projection_rows")
    if cached is not None and cached[0] is masks:
        return cached[1]

    starts = context.kvb_gdn_inputs["query_start_loc"]
    rows = []
    for request_index, (first, last) in enumerate(zip(starts, starts[1:])):
        mask = masks.get(request_index)
        if mask is None:
            rows.extend(range(first, last))
        else:
            rows.extend(first + offset for offset, skip in enumerate(mask) if not skip)
    active = None
    if len(rows) != starts[-1]:
        host_rows = torch.tensor(rows, dtype=torch.long, device="cpu", pin_memory=device.type == "npu")
        active = host_rows.to(device, non_blocking=True)
    selective["projection_rows"] = (masks, active)
    return active


def _scatter_token_rows(values: torch.Tensor, indices: torch.Tensor, num_tokens: int) -> torch.Tensor:
    return values.new_zeros((num_tokens, *values.shape[1:])).index_copy_(0, indices, values)


class AscendQwen3NextAttention(Qwen3NextAttention):
    def forward(
        self,
        positions: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        kvb_active_rows: torch.Tensor | None = None,
    ):
        profile = getattr(get_forward_context(), "kvb_profile", None)
        num_tokens = hidden_states.shape[0]
        if kvb_active_rows is not None:
            hidden_states = hidden_states.index_select(0, kvb_active_rows)
            positions = positions.index_select(-1, kvb_active_rows)
            if profile:
                profile.mark("fa_gather")
        qkv, _ = self.qkv_proj(hidden_states)
        if profile:
            profile.mark("fa_in_proj")
        if "qwen3_5" in self.config.model_type:
            cos_sin = self.rotary_emb.cos_sin_cache[positions]
            if cos_sin.device != qkv.device:
                cos_sin = cos_sin.to(qkv.device)
            if cos_sin.dtype != qkv.dtype:
                cos_sin = cos_sin.to(qkv.dtype)

            q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                qkv=qkv,
                q_weight=1.0 + self.q_norm.weight,
                k_weight=1.0 + self.k_norm.weight,
                cos_sin=cos_sin,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                eps=self.config.rms_norm_eps,
                mrope_section=self.rotary_emb.mrope_section,
                is_interleaved=self.rotary_emb.mrope_interleaved,
                rope_dim=self.rotary_emb.rotary_dim,
                has_gate=self.attn_output_gate,
            )
        else:
            if self.attn_output_gate:
                q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
                orig_shape = q_gate.shape[:-1]
                q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
                q, gate = torch.chunk(q_gate, 2, dim=-1)
                q = q.reshape(*orig_shape, -1)
                gate = gate.reshape(*orig_shape, -1)
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(-1, self.num_heads * self.head_dim)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.num_kv_heads * self.head_dim)

            q, k = self.rotary_emb(positions, q, k)

        if profile:
            profile.mark("fa_norm_rope")
        if kvb_active_rows is not None:
            # Paged KV slots and causal positions refer to the full runner batch.
            q = _scatter_token_rows(q, kvb_active_rows, num_tokens)
            k = _scatter_token_rows(k, kvb_active_rows, num_tokens)
            v = _scatter_token_rows(v, kvb_active_rows, num_tokens)
            if profile:
                profile.mark("fa_scatter")
        attn_output = self.attn(q, k, v)
        if profile:
            profile.mark("fa_return")
        if kvb_active_rows is not None:
            attn_output = attn_output.index_select(0, kvb_active_rows)
            if profile:
                profile.mark("fa_gather")

        if self.attn_output_gate:
            gate = torch.sigmoid(gate)
            attn_output = attn_output * gate

        projected, _ = self.o_proj(attn_output)
        if profile:
            profile.mark("fa_gate_out_proj")
        if kvb_active_rows is None:
            output.copy_(projected)
        else:
            output.zero_().index_copy_(0, kvb_active_rows, projected)
        if profile:
            profile.mark("fa_scatter")


class AscendQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor = None,
        **kwargs: object,
    ):
        # FA may publish a new mask for the next layer during this forward.
        profile = getattr(get_forward_context(), "kvb_profile", None)
        if profile:
            profile.mark()
        active_rows = _kvb_active_rows(hidden_states.device)
        if profile:
            profile.mark("active_rows")
        num_tokens = hidden_states.shape[0]
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.layer_idx == 0 and _EXTRA_CTX.flash_comm_v1_enabled:
            tp_size = get_tensor_model_parallel_world_size()
            n_out = (hidden_states.shape[0] + tp_size - 1) // tp_size
            hidden_dim = hidden_states.shape[-1]
            self_attention_output = torch.empty(
                (n_out, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
            )
        else:
            self_attention_output = torch.empty_like(hidden_states)

        if profile:
            profile.mark("input_norm")
        if self.layer_type == "linear_attention":
            self.linear_attn(
                hidden_states=hidden_states,
                output=self_attention_output,
            )
            if profile:
                profile.mark("gdn_return")
        elif self.layer_type == "full_attention":
            attention_kwargs = {}
            if active_rows is not None:
                attention_kwargs["kvb_active_rows"] = active_rows
            self.self_attn(
                hidden_states=hidden_states,
                output=self_attention_output,
                positions=positions,
                **attention_kwargs,
            )
        else:
            raise ValueError("Invalid layer_type")
        hidden_states = self_attention_output
        if active_rows is not None:
            hidden_states = hidden_states.index_select(0, active_rows)
            residual = residual.index_select(0, active_rows)
            if profile:
                profile.mark("residual_gather")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype) + 1)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if profile:
            profile.mark("post_norm")
        hidden_states = self.mlp(hidden_states)
        if profile:
            profile.mark("mlp")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, {len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype) + 1)

        if active_rows is not None:
            hidden_states = _scatter_token_rows(hidden_states, active_rows, num_tokens)
            residual = _scatter_token_rows(residual, active_rows, num_tokens)
            if profile:
                profile.mark("residual_scatter")
        return hidden_states, residual


Qwen3_5DecoderLayer.forward = AscendQwen3_5DecoderLayer.forward
Qwen3NextAttention.forward = AscendQwen3NextAttention.forward

# Bypass upstream's NotImplementedError for mamba_cache_mode="all" in
# Qwen3_5ForConditionalGeneration.__init__. Upstream hasn't merged
# all-mode support (PR #26807), but we implement it in vllm-ascend.
_original_qwen35_init = Qwen3_5ForConditionalGeneration.__init__


@contextmanager
def _temporary_mamba_cache_mode(cache_config, mode: str):
    saved_mode = cache_config.mamba_cache_mode
    if saved_mode == mode:
        yield
        return
    cache_config.mamba_cache_mode = mode
    try:
        yield
    finally:
        cache_config.mamba_cache_mode = saved_mode


def _patched_qwen35_init(self, *, vllm_config, prefix=""):
    cache_config = vllm_config.cache_config
    if cache_config.mamba_cache_mode != "all":
        _original_qwen35_init(self, vllm_config=vllm_config, prefix=prefix)
        return

    with _temporary_mamba_cache_mode(cache_config, "align"):
        _original_qwen35_init(self, vllm_config=vllm_config, prefix=prefix)

    # GDN instances were constructed while the mode was temporarily "align".
    # Refresh the sidecar flag after restoring "all", before cache specs are read.
    from vllm_ascend.patch.platform.patch_mamba_config import _qwen35_g_cache_enabled

    save_g = _qwen35_g_cache_enabled(vllm_config)
    for layer in self.modules():
        if hasattr(layer, "_save_g_to_kv_cache"):
            layer._save_g_to_kv_cache = save_g


Qwen3_5ForConditionalGeneration.__init__ = _patched_qwen35_init
