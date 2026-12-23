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
#

import logging
from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace

import torch
import torch_npu
from einops import rearrange
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fla.ops import (
    fused_recurrent_gated_delta_rule,
)
from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd
from vllm.model_executor.layers.mamba.gdn_linear_attn import GatedDeltaNetAttention
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule, prepare_chunk_gdn_wy
from vllm_ascend.ops.triton.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from vllm_ascend.ops.triton.fla.chunk_o import chunk_fwd_o
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat
from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd as chunk_l2norm_fwd
from vllm_ascend.ops.triton.fla.sigmoid_gating import fused_sigmoid_gating_delta_rule_update
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_npu
from vllm_ascend.utils import enable_sp

# Inherit vLLM handlers (and UCM capture); vllm_ascend is a separate root.
logger = init_logger("vllm.kvb.gdn")

# ──────────────────────────────────────────────────────────────────
# All-mode prefix caching helpers (P4)
# ──────────────────────────────────────────────────────────────────


def _nonzero_flat(mask: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(mask, as_tuple=False).flatten()


def _copy_slots_if_needed(
    state_pool: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    *,
    host_slots: tuple[int, int] | None = None,
) -> None:
    if host_slots is not None:
        source, destination = host_slots
        if source >= 0 and destination >= 0 and source != destination:
            state_pool[destination].copy_(state_pool[source])
        return

    copy_idx = _nonzero_flat((src_slots >= 0) & (dst_slots >= 0) & (src_slots != dst_slots))
    if copy_idx.numel() == 0:
        return

    src = src_slots.index_select(0, copy_idx).long()
    dst = dst_slots.index_select(0, copy_idx).long()
    state_pool[dst] = state_pool[src]


def _log_decode_state_copy_dispatch(layer, attn_metadata, context) -> None:
    """Log the consumed flag, once per reason on the first decode GDN layer.

    Only inspect host metadata. Do not print or transfer SOURCE/DEST tensors.
    This is a dispatch diagnostic, not proof of a full graph replay.
    """
    if not getattr(attn_metadata, "is_all_mode", False) or attn_metadata.num_decodes <= 0:
        return
    owner = getattr(context, "_gdn_state_copy_log_owner", None)
    if owner is None:
        context._gdn_state_copy_log_owner = layer.prefix
    elif owner != layer.prefix:
        return
    skip = getattr(attn_metadata, "skip_state_copy", False)
    reason = getattr(attn_metadata, "skip_state_copy_reason", "missing_reason")
    key = (skip, reason)
    seen = getattr(layer, "_decode_state_copy_logged", None)
    if seen is None:
        seen = layer._decode_state_copy_logged = set()
    if key in seen or len(seen) >= 12:
        return
    seen.add(key)
    logger.info(
        "GDN STATE COPY dispatch layer=%s skip_state_copy=%s copy_check=%s "
        "reason=%s runtime_mode=%s num_decodes=%s num_prefills=%s file=%s",
        layer.prefix, skip, "bypassed" if skip else "enabled", reason,
        getattr(context, "cudagraph_runtime_mode", None),
        attn_metadata.num_decodes, attn_metadata.num_prefills, __file__,
    )


def _build_initial_state(
    ssm_state: torch.Tensor,
    metadata,
    num_decodes: int,
    num_prefills: int,
    transpose_state: bool = True,
) -> torch.Tensor:
    """Assemble initial_state tensor for chunk kernel from pool slots.

    Reads SOURCE pool slots for both decode and prefill sequences.
    Decode uses block_state_indices[:num_decodes] (SOURCE = last-computed block).
    Prefill uses block_state_indices[num_decodes:] (SOURCE = last-computed block).
    Sequences without initial state (has_initial_state=False) are zeroed.

    Args:
        ssm_state: Pool tensor [N_pool, H, K/V, V/K]
        metadata: GDNAttentionMetadata with all-mode fields
        num_decodes: Number of decode sequences
        num_prefills: Number of prefill sequences
        transpose_state: If True, transpose pool [V,K]->[K,V] for kernel
                         (Qwen3Next=True, Qwen3.5=False)

    Returns:
        initial_state: [num_seqs, H, K, V] in kernel layout
    """
    host_slots = getattr(metadata, "kvb_segment_slots", None)
    if host_slots is not None:
        source, _ = host_slots
        if source < 0:
            return ssm_state.new_zeros(1, *ssm_state.shape[1:])
        initial = ssm_state[source : source + 1]
        if transpose_state:
            initial = initial.transpose(-1, -2)
        return initial.contiguous()

    num_seqs = num_decodes + num_prefills
    initial = ssm_state.new_zeros(num_seqs, *ssm_state.shape[1:])

    source_slots = metadata.block_state_indices  # [num_seqs]

    if num_decodes > 0:
        d_slots = source_slots[:num_decodes]
        valid_idx = _nonzero_flat(d_slots >= 0)
        if valid_idx.numel() > 0:
            state = ssm_state[d_slots.index_select(0, valid_idx).long()]
            if transpose_state:
                state = state.transpose(-1, -2).contiguous()
            initial.index_copy_(0, valid_idx, state)

    if num_prefills > 0:
        p_slots = source_slots[num_decodes:]
        valid_idx = _nonzero_flat(p_slots >= 0)
        if valid_idx.numel() > 0:
            state = ssm_state[p_slots.index_select(0, valid_idx).long()]
            if transpose_state:
                state = state.transpose(-1, -2).contiguous()
            initial.index_copy_(0, valid_idx + num_decodes, state)
        # Zero out prefill seqs without initial state
        has_init = metadata.has_initial_state
        if has_init is not None:
            no_init = ~has_init[num_decodes:]
            initial[num_decodes:][no_init] = 0

    return initial


def _write_final_states(
    ssm_state: torch.Tensor,
    final_state: torch.Tensor,
    metadata,
    num_decodes: int,
    transpose_state: bool = True,
) -> None:
    """Write kernel final_state back to DEST pool slots.

    DEST = non_spec_state_indices_tensor (overridden to last-scheduled block).

    Args:
        ssm_state: Pool tensor [N_pool, H, K/V, V/K]
        final_state: [num_seqs, H, K, V] from kernel
        metadata: GDNAttentionMetadata with all-mode fields
        num_decodes: Number of decode sequences
        transpose_state: If True, transpose kernel [K,V]->[V,K] for pool
    """
    host_slots = getattr(metadata, "kvb_segment_slots", None)
    if host_slots is not None:
        _, destination = host_slots
        if destination >= 0:
            state = final_state[0].transpose(-1, -2) if transpose_state else final_state[0]
            ssm_state[destination].copy_(state)
        return

    dest_slots = metadata.non_spec_state_indices_tensor  # [num_seqs]

    if num_decodes > 0:
        d_dest = dest_slots[:num_decodes]
        valid_idx = _nonzero_flat(d_dest >= 0)
        if valid_idx.numel() > 0:
            state = final_state[:num_decodes].index_select(0, valid_idx).to(ssm_state.dtype)
            if transpose_state:
                state = state.transpose(-1, -2).contiguous()
            ssm_state[d_dest.index_select(0, valid_idx).long()] = state

    num_prefills = final_state.shape[0] - num_decodes
    if num_prefills > 0:
        p_dest = dest_slots[num_decodes:]
        valid_idx = _nonzero_flat(p_dest >= 0)
        if valid_idx.numel() > 0:
            state = final_state[num_decodes:].index_select(0, valid_idx).to(ssm_state.dtype)
            if transpose_state:
                state = state.transpose(-1, -2).contiguous()
            ssm_state[p_dest.index_select(0, valid_idx).long()] = state


def _scatter_intermediate_states(
    ssm_state: torch.Tensor,
    chunk_history: torch.Tensor,
    metadata,
    num_decodes: int,
    transpose_state: bool = True,
) -> None:
    """Write intermediate block boundary states from chunk_history to pool.

    Metadata builder precomputes a flattened scatter plan:
    - scatter_src_indices_tensor: indices into chunk_history
    - scatter_dst_slots_tensor: destination pool slots in ssm_state

    Args:
        ssm_state: Pool tensor [N_pool, H, K/V, V/K]
        chunk_history: [total_chunks, H, K, V] intermediate states from kernel
        metadata: GDNAttentionMetadata with all-mode fields
        num_decodes: Number of decode sequences
        transpose_state: If True, transpose kernel [K,V]->[V,K] for pool
    """
    del num_decodes

    src_indices = getattr(metadata, "scatter_src_indices_tensor", None)
    dst_slots = getattr(metadata, "scatter_dst_slots_tensor", None)
    if src_indices is None or dst_slots is None or src_indices.numel() == 0:
        return

    write_states = chunk_history.index_select(0, src_indices.long()).to(ssm_state.dtype)
    if dst_slots.numel() != write_states.shape[0]:
        raise RuntimeError(
            "Scatter plan mismatch: scatter_dst_slots_tensor and gathered chunk_history rows must have the same length."
        )
    if write_states.numel() == 0:
        return

    if transpose_state:
        write_states = write_states.transpose(-1, -2).contiguous()
    ssm_state[dst_slots.long()] = write_states
    return

def _scatter_intermediate_conv_states(
    conv_state_raw: torch.Tensor,
    mixed_qkv: torch.Tensor,
    metadata,
) -> None:
    """Save all-mode intermediate conv states without recomputing conv1d.

    For a causal conv with width W, the state at a block boundary is exactly
    the last W-1 *input* tokens before that boundary.  Therefore all-mode does
    not need a special convolution kernel just to materialize intermediate
    conv states: gather the corresponding mixed_qkv windows and scatter them
    into the same block slots used by the SSM intermediate-state plan.

    conv_state_raw layout: [num_cache_lines, state_len, dim]
    mixed_qkv layout:      [num_tokens, dim]
    """
    boundary_ends = getattr(metadata, "conv_scatter_end_indices_tensor", None)
    dst_slots = getattr(metadata, "scatter_dst_slots_tensor", None)
    if boundary_ends is None or dst_slots is None or boundary_ends.numel() == 0:
        return

    if mixed_qkv.dim() != 2:
        raise RuntimeError(
            "all-mode native conv-state scatter expects mixed_qkv to be "
            f"2-D [num_tokens, dim], got shape={tuple(mixed_qkv.shape)}"
        )
    if boundary_ends.numel() != dst_slots.numel():
        raise RuntimeError(
            "Conv-state scatter plan mismatch: boundary end indices and "
            "destination slots must have the same length."
        )

    state_len = conv_state_raw.shape[-2]
    offsets = torch.arange(state_len, device=mixed_qkv.device, dtype=torch.long)
    token_indices = boundary_ends.long().unsqueeze(1) - state_len + offsets.unsqueeze(0)
    flat_indices = token_indices.reshape(-1)
    write_states = mixed_qkv.index_select(0, flat_indices).reshape(
        boundary_ends.numel(), state_len, mixed_qkv.shape[-1]
    )
    conv_state_raw[dst_slots.long()] = write_states.to(conv_state_raw.dtype)

def _copy_core_attn_output(
    core_attn_out: torch.Tensor,
    source: torch.Tensor | None,
    num_actual_tokens: int,
) -> None:
    if source is None:
        raise RuntimeError("Expected non-empty core attention output before merge.")
    if not enable_sp():
        core_attn_out[:num_actual_tokens] = source.squeeze(0)
    else:
        core_attn_out[:num_actual_tokens] = source.squeeze(0)[:num_actual_tokens]


def _run_all_mode_non_spec_conv1d(
    mixed_qkv_non_spec: torch.Tensor | None,
    conv_state_raw: torch.Tensor,
    conv_weights: torch.Tensor,
    attn_metadata,
    non_spec_state_indices_tensor: torch.Tensor,
    conv_bias: torch.Tensor | None,
    activation: bool,
) -> torch.Tensor | None:
    if mixed_qkv_non_spec is None:
        return None

    num_decodes = attn_metadata.num_decodes
    if attn_metadata.num_prefills > 0:
        # The native CausalConv1d op uses one cache slot per sequence for both
        # initial-state load and final-state writeback.  All-mode keeps SOURCE
        # and DEST separate, so first seed DEST from SOURCE when needed.
        src_slots = attn_metadata.block_state_indices
        dst_slots = non_spec_state_indices_tensor
        _copy_slots_if_needed(
            conv_state_raw, src_slots, dst_slots, host_slots=getattr(attn_metadata, "kvb_segment_slots", None),
        )

        # Intermediate all-mode conv states do not require convolution output:
        # they are just the last (width - 1) mixed_qkv inputs at each completed
        # block boundary.  Materialize them directly before invoking the native
        # op, while mixed_qkv still contains the pre-convolution inputs.
        _scatter_intermediate_conv_states(
            conv_state_raw,
            mixed_qkv_non_spec,
            attn_metadata,
        )        

        conv_weights_T = conv_weights.transpose(0, 1)
        activation_num = 1 if activation else 0
        (
            query_start_loc_opt,
            cache_indices_opt,
            initial_state_mode_opt,
        ) = get_non_spec_causal_conv1d_host_args(attn_metadata)
        return torch.ops._C_ascend.npu_causal_conv1d_custom(
            mixed_qkv_non_spec,
            conv_weights_T,
            conv_state=conv_state_raw,
            bias_opt=conv_bias,
            query_start_loc_opt=query_start_loc_opt,
            cache_indices_opt=cache_indices_opt,
            initial_state_mode_opt=initial_state_mode_opt,
            num_accepted_tokens_opt=[],
            activation_mode=activation_num,
            pad_slot_id=PAD_SLOT_ID,
            run_mode=0,
        )            

    if num_decodes > 0:
        conv_state = conv_state_raw.transpose(-1, -2)
        if not getattr(attn_metadata, "skip_state_copy", False):
            src_slots = attn_metadata.block_state_indices[:num_decodes]
            dst_slots = non_spec_state_indices_tensor[:num_decodes]
            _copy_slots_if_needed(
                conv_state, src_slots, dst_slots, host_slots=getattr(attn_metadata, "kvb_segment_slots", None),
            )
        return causal_conv1d_update_npu(
            mixed_qkv_non_spec,
            conv_state,
            conv_weights,
            conv_bias,
            activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_decodes],
            validate_data=True,
        )

    return None


def _run_all_mode_non_spec_recurrent(
    query_non_spec: torch.Tensor,
    key_non_spec: torch.Tensor,
    value_non_spec: torch.Tensor,
    g_non_spec: torch.Tensor | None,
    beta_non_spec: torch.Tensor | None,
    ssm_state: torch.Tensor,
    attn_metadata,
    non_spec_query_start_loc: torch.Tensor,
    non_spec_state_indices_tensor: torch.Tensor,
    *,
    transpose_state: bool,
    use_torch_npu_kernel: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    num_decodes = attn_metadata.num_decodes
    if attn_metadata.num_prefills > 0:
        initial_state = _build_initial_state(
            ssm_state,
            attn_metadata,
            num_decodes,
            attn_metadata.num_prefills,
            transpose_state=transpose_state,
        )
        chunk_meta = get_non_spec_chunked_prefill_meta(attn_metadata)
        chunk_meta, direct_cache_write = prepare_fp32_cache_checkpoints(
            chunk_meta, attn_metadata, ssm_state, transpose_state,
        )
        if getattr(attn_metadata, "kvb_checkpoint_states", None) is not None:
            chunk_meta = copy(chunk_meta)
            chunk_meta.checkpoint_positions = attn_metadata.kvb_checkpoint_positions
            chunk_meta.checkpoint_states = attn_metadata.kvb_checkpoint_states
        if recompute := getattr(attn_metadata, "kvb_recompute_checkpoints", None):
            if recompute[0].shape[0] != chunk_meta.chunk_indices_chunk64.shape[0]:
                raise ValueError("GDN recompute checkpoint tile layout does not match prefill metadata")
            chunk_meta = copy(chunk_meta)
            chunk_meta.recompute_checkpoints = recompute
        core_attn_out_non_spec, last_recurrent_state, chunk_history = chunk_gated_delta_rule(
            q=query_non_spec,
            k=key_non_spec,
            v=value_non_spec,
            g=g_non_spec,
            beta=beta_non_spec,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=non_spec_query_start_loc,
            prebuilt_meta=chunk_meta,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            return_intermediate_states=True,
            state_dtype=ssm_state.dtype,
        )
        _write_final_states(
            ssm_state,
            last_recurrent_state,
            attn_metadata,
            num_decodes,
            transpose_state=transpose_state,
        )
        if chunk_history is not None and not direct_cache_write:
            _scatter_intermediate_states(
                ssm_state,
                chunk_history.squeeze(0),
                attn_metadata,
                num_decodes,
                transpose_state=transpose_state,
            )
        return core_attn_out_non_spec, last_recurrent_state

    if num_decodes > 0:
        if not getattr(attn_metadata, "skip_state_copy", False):
            src_slots = attn_metadata.block_state_indices[:num_decodes]
            dst_slots = non_spec_state_indices_tensor[:num_decodes]
            _copy_slots_if_needed(
                ssm_state, src_slots, dst_slots, host_slots=getattr(attn_metadata, "kvb_segment_slots", None),
            )
        if use_torch_npu_kernel:
            cu_seqlens = non_spec_query_start_loc[: num_decodes + 1]
            actual_seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            query_non_spec = l2norm_fwd(query_non_spec)
            key_non_spec = l2norm_fwd(key_non_spec)
            return (
                torch_npu.npu_recurrent_gated_delta_rule(
                    query=query_non_spec.squeeze(0),
                    key=key_non_spec.squeeze(0),
                    value=value_non_spec.squeeze(0),
                    g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                    beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                    state=ssm_state,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=non_spec_state_indices_tensor[:num_decodes],
                ).unsqueeze(0),
                None,
            )
        return fused_recurrent_gated_delta_rule(
            q=query_non_spec,
            k=key_non_spec,
            v=value_non_spec,
            g=g_non_spec,
            beta=beta_non_spec,
            initial_state=ssm_state,
            inplace_final_state=True,
            cu_seqlens=non_spec_query_start_loc[: num_decodes + 1],
            ssm_state_indices=non_spec_state_indices_tensor[:num_decodes],
            use_qk_l2norm_in_kernel=True,
        )

    return None, None


def to_int64_tuple(tensor: torch.Tensor) -> tuple[int, ...]:
    tensor = tensor.to(torch.int64)
    if tensor.dim() == 0:
        return (tensor.item(),)
    return tuple(tensor.tolist())


def _require_non_spec_prefill_fallback_meta(attn_metadata, field_name: str):
    fallback_meta = getattr(attn_metadata, "non_spec_prefill_fallback_meta", None)
    if fallback_meta is None:
        raise RuntimeError(
            f"Expected attn_metadata.non_spec_prefill_fallback_meta.{field_name} for patched GDN non-spec prefill path."
        )
    return fallback_meta


def get_non_spec_causal_conv1d_host_args(attn_metadata) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    fallback_meta = _require_non_spec_prefill_fallback_meta(attn_metadata, "causal_conv1d")
    causal_conv1d_meta = fallback_meta.causal_conv1d
    return (
        to_int64_tuple(causal_conv1d_meta.query_start_loc_cpu),
        to_int64_tuple(causal_conv1d_meta.cache_indices_cpu),
        to_int64_tuple(causal_conv1d_meta.has_initial_state_cpu),
    )


def get_non_spec_chunked_prefill_meta(attn_metadata):
    fallback_meta = _require_non_spec_prefill_fallback_meta(attn_metadata, "chunk")
    return fallback_meta.chunk


# KVB eager segmentation and current-forward scratch state.
# Scalar decay is the KVB writer contract, not a general delta-rule inverse.


def has_kvb_chunks(metadata):
    """Detect KVB candidates and later prefill steps with private live state."""
    requests = getattr(metadata, "request_meta", {})
    for request in requests.values():
        if (getattr(request, "private_prefill", False)
                or getattr(request, "end_prefix_save", None) is not None
                or getattr(request, "recompute_checkpoints", None)
                or getattr(request, "history_targets", None)
                or getattr(request, "end_prefix_resumed", False)):
            return True
        chunks = getattr(request, "mamba_load_chunk_meta", ()) or getattr(request, "load_chunk_meta", ())
        if isinstance(chunks, (list, tuple)) and chunks and hasattr(chunks[0], "groups"):
            return True
    children = getattr(metadata, "metadata", ())
    if isinstance(children, dict):
        children = list(children.values())
    return isinstance(children, (list, tuple)) and any(has_kvb_chunks(child) for child in children)


def build_kvb_gdn_host_metadata(metadata, block_table_cpu, seq_lens_cpu, query_start_loc_cpu):
    """Mirror the all-mode SOURCE slots from the runner's CPU inputs."""
    count = metadata.num_decodes + metadata.num_prefills
    tables = block_table_cpu[:count].tolist()
    starts = query_start_loc_cpu[:count + 1].tolist()
    lengths = seq_lens_cpu[:count].tolist()
    contexts = [length - (end - begin) for length, begin, end in zip(lengths, starts, starts[1:])]
    block_size = metadata.mamba_block_size
    sources = [row[(length - 1) // block_size] if length > 0 else -1 for row, length in zip(tables, contexts)]
    if metadata.has_initial_state is not None:
        initialized = [length > 0 for length in contexts]
    else:
        initialized = [slot >= 0 for slot in sources]
    return tables, sources, initialized


def get_kvb_gdn_host_metadata(context, metadata):
    """Read scheduling metadata once for layers sharing it in this forward."""
    cache = getattr(context, "kvb_gdn_host_metadata", None)
    key = id(metadata)
    if cache is not None and key in cache:
        return cache[key]

    host_metadata = getattr(metadata, "kvb_gdn_host_metadata", None)
    if host_metadata is None:
        tables = metadata.block_table_2d.detach().cpu().tolist()
        sources = metadata.block_state_indices.detach().cpu().tolist()
        initial = metadata.has_initial_state
        initialized = initial.detach().cpu().tolist() if initial is not None else [slot >= 0 for slot in sources]
        host_metadata = (tables, sources, initialized)
    if cache is not None:
        cache[key] = host_metadata
    return host_metadata


def _kvb_log_layer_name(name):
    _, has_index, suffix = name.partition("layers.")
    index = suffix.split(".", 1)[0]
    return str(int(index) + 1) if has_index and index.isdecimal() else name


def _log_kvb_recompute_summary(context):
    request_ids = context.kvb_reuse_request_ids
    if not request_ids or context.kvb_reuse_log_rank != 0 or not logger.isEnabledFor(logging.DEBUG):
        return
    inputs = context.kvb_gdn_inputs
    stats = context.kvb_reuse_stats
    for index, request_id in enumerate(inputs["request_ids"]):
        if request_id not in request_ids:
            continue
        begin, end = inputs["query_start_loc"][index : index + 2]
        position = inputs["positions"][index]
        total = end - begin
        if not total or position >= inputs["prompt_lengths"][index]:
            continue
        counts = []
        for kind in ("fa", "mamba"):
            counts.append(
                ",".join(
                    f"{_kvb_log_layer_name(layer)}:{total - rows[request_id]}/{rows[request_id]}"
                    for layer, rows in stats.get(kind, {}).items()
                    if request_id in rows
                ) or "-"
            )
        details = ""
        if hasattr(context, "kvb_selective_fallback"):
            fallback = context.kvb_selective_fallback.get(request_id, 0)
            eligible = sum((context.kvb_selective or {}).get("candidates", {}).get(index, ()))
            details = f" mandatory={total - eligible - fallback} eligible={eligible} head_fallback={fallback}"
        selection = ",".join(
            f"{_kvb_log_layer_name(layer)}:{candidates}/{scored}/{retained}"
            for layer, (candidates, scored, retained) in context.kvb_selection_stats.get(request_id, {}).items()
        )
        logger.debug(
            "KVB RECOMPUTE request=%s step=[%d,%d) tokens=%d target_ratio=%s "
            "fa(recomputed/skipped)=%s gdn(recomputed/skipped)=%s fa_selection(candidates/scored/retained)=%s%s",
            request_id, position, position + total, total, context.kvb_selective_target_ratio,
            *counts, selection or "-", details,
        )


@contextmanager
def kvb_forward_input_context(context, input_batch, query_start_loc, enabled, *, allow_reuse=None):
    """Publish CPU request ordering before the connector starts loading."""
    context.kvb_gdn_meta = {}
    context.kvb_gdn_inputs = None
    context.kvb_gdn_cross_step_inputs = {}
    context.kvb_gdn_host_metadata = {}
    context.kvb_gdn_segment_chunk_meta = {}
    context.kvb_gdn_segment_metadata = {}
    context.kvb_gdn_plan_log_owner = None
    context.kvb_gdn_cache_write_limits = {}
    context.kvb_recompute_targets = {}
    context.kvb_recompute_states = {}
    context.kvb_end_prefix_positions_cache = {}
    context.kvb_fp32_cache_checkpoint_slots = {}
    context.kvb_gdn_allow_reuse = enabled if allow_reuse is None else allow_reuse
    context.kvb_beta_correction = False
    context.kvb_reuse_stats = {}
    context.kvb_selective = None
    context.kvb_history = None
    context.kvb_selection_stats = {}
    context.kvb_selective_fallback = {}
    context.kvb_selective_target_ratio = None
    context.kvb_reuse_block_size = None
    context.kvb_reuse_log_rank = 0
    context.kvb_reuse_request_ids = None
    if enabled:
        count = len(input_batch.req_ids)
        context.kvb_gdn_inputs = {
            "request_ids": tuple(input_batch.req_ids),
            "query_start_loc": query_start_loc[: count + 1].tolist(),
            "positions": input_batch.num_computed_tokens_cpu[:count].tolist(),
            "prompt_lengths": input_batch.num_prompt_tokens[:count].tolist(),
        }
    try:
        metadata = getattr(context, "attn_metadata", None)
        if enabled and isinstance(metadata, dict):
            # Share the host plan with the connector before it starts loading.
            for group_metadata in metadata.values():
                if getattr(group_metadata, "is_all_mode", False):
                    get_kvb_gdn_host_metadata(context, group_metadata)
        yield
        if enabled and context.kvb_reuse_block_size:
            _log_kvb_recompute_summary(context)
    finally:
        context.kvb_gdn_meta = {}
        context.kvb_beta_correction = False
        context.kvb_gdn_inputs = None
        context.kvb_gdn_cross_step_inputs = {}
        context.kvb_gdn_host_metadata = None
        context.kvb_gdn_segment_chunk_meta = None
        context.kvb_gdn_segment_metadata = None
        context.kvb_gdn_plan_log_owner = None
        context.kvb_gdn_cache_write_limits = {}
        context.kvb_recompute_targets = {}
        context.kvb_recompute_states = {}
        context.kvb_end_prefix_positions_cache = None
        context.kvb_fp32_cache_checkpoint_slots = None
        context.kvb_selective = None
        context.kvb_history = None
        context.kvb_selection_stats = None
        context.kvb_reuse_stats = None
        context.kvb_reuse_request_ids = None


def kvb_sidecar_log_decay(g: torch.Tensor, beta: torch.Tensor, head_k_dim: int) -> torch.Tensor:
    """Approximate the delta update with E[k k^T] = I / head_k_dim for normalized keys.

    Only the KVB sidecar gets this FP32 correction. The recurrent kernel still
    needs the original g and sigmoid beta, including for the recomputed heads.
    """
    if g.shape != beta.shape or head_k_dim <= 0:
        raise ValueError("KVB beta correction requires matching gates and a positive key head dimension")
    return g.float() + torch.log1p(-beta.float() / head_k_dim)


def compose_reused_gdn_states(clean, log_decay, initial):
    """Compose every endpoint against the SAME entry state, in FP32."""
    decay = log_decay.float().exp()
    decay = decay.reshape(*decay.shape, *([1] * (clean.ndim - 2)))
    return clean.float() + decay * initial.float().unsqueeze(0)


def iter_compute_and_reuse_segments(
    start, length, block_size, hits, *, allow_ahead=False, allow_unaligned_ahead=False, merge_compute_from=None,
):
    """Yield compute/reuse spans, coalescing misses from the cache write limit."""
    cursor, end = start, start + length
    for hit in sorted(hits, key=lambda hit: hit["destination_start"]):
        first = hit["destination_start"]
        last = first + hit["length"]
        ahead = (
            allow_ahead and "next_step_state" in hit
            and (end % block_size == 0 or allow_unaligned_ahead)
            and 0 < last - end < block_size
        )
        checkpoint_start = hit.get("checkpoint_start", first)
        reuse_size = hit.get("reuse_block_size", block_size)
        if (first < cursor or first >= end or (last > end and not ahead)
                or reuse_size <= 0 or block_size % reuse_size
                or not 0 <= first - checkpoint_start < reuse_size
                or (not hit.get("partial") and (last - checkpoint_start) % reuse_size)
                or (reuse_size < block_size and not hit.get("partial") and last - checkpoint_start != reuse_size)):
            raise ValueError("KVB spans must be disjoint, in-range complete source blocks")
        while cursor < first:
            merge = merge_compute_from is not None and cursor >= merge_compute_from
            stop = first if merge else min(first, (cursor // block_size + 1) * block_size)
            yield cursor, stop, None
            cursor = stop
        yield first, last, hit
        cursor = last
    while cursor < end:
        merge = merge_compute_from is not None and cursor >= merge_compute_from
        stop = end if merge else min(end, (cursor // block_size + 1) * block_size)
        yield cursor, stop, None
        cursor = stop


def get_kvb_gdn_segment_chunk_meta(context, length, num_heads, device):
    """Share immutable segment indices across layers, bounded to this forward."""
    # Lazy import avoids a worker-patch/custom-op import cycle during startup.
    from vllm_ascend.patch.worker.patch_gdn_attn import build_gdn_segment_chunk_meta

    cache = getattr(context, "kvb_gdn_segment_chunk_meta", None)
    if cache is None:
        context.kvb_gdn_segment_chunk_meta = cache = {}
    key = (length, num_heads, torch.device(device))
    if key not in cache:
        cache[key] = build_gdn_segment_chunk_meta(length, num_heads, torch.device(device))
    return cache[key]


def build_gdn_segment_metadata(
    base, *, start, length, source, destination, is_prefill, device, chunk_meta=None, save_g=True,
    context=None, g_destination=None,
):
    """Build single-sequence metadata for a contiguous computation.

    Build dedicated indices for the sliced tokens and share them across layers
    with the same segment and cache slots in this forward.
    """
    if is_prefill and chunk_meta is None:
        raise ValueError("KVB prefill segments require prebuilt chunk metadata")
    device = torch.device(device)
    g_destination = destination if g_destination is None else g_destination
    cache = getattr(context, "kvb_gdn_segment_metadata", None)
    key = (id(base), start, length, source, destination, is_prefill, device, id(chunk_meta), save_g, g_destination)
    if cache is not None and key in cache:
        return cache[key]

    # Upload the host values together. Keep the pinned buffer with the
    # metadata, and let all layers sharing this segment reuse the device views.
    host = torch.tensor(
        [0, length, source, destination], dtype=torch.int32, device="cpu", pin_memory=device.type != "cpu",
    )
    packed = host.to(device=device, non_blocking=True)
    meta = copy(base)
    # Segments replace SOURCE/DEST slots, invalidating the whole-batch proof.
    meta.skip_state_copy = False
    meta.skip_state_copy_reason = "segmented_metadata"
    meta.kvb_segment_slots = (source, destination)
    meta.num_decodes = int(not is_prefill)
    meta.num_prefills = int(is_prefill)
    meta.num_actual_tokens = length
    meta.num_prefill_tokens = length if is_prefill else 0
    meta.num_decode_tokens = length if not is_prefill else 0
    meta.query_start_loc = packed[:2]
    meta.non_spec_query_start_loc = meta.query_start_loc
    meta.block_state_indices = packed[2:3]
    meta.non_spec_state_indices_tensor = packed[3:4]
    meta.has_initial_state = meta.block_state_indices >= 0
    meta.spec_sequence_masks = None
    meta.spec_state_indices_tensor = None
    meta.spec_query_start_loc = None
    meta.spec_token_indx = None
    meta.non_spec_token_indx = None
    meta.scatter_src_indices_tensor = None
    meta.scatter_dst_slots_tensor = None
    meta.conv_scatter_end_indices_tensor = None
    meta.non_spec_prefill_fallback_meta = SimpleNamespace(
        chunk=chunk_meta,
        causal_conv1d=SimpleNamespace(
            query_start_loc_cpu=host[:2],
            cache_indices_cpu=host[3:4],
            has_initial_state_cpu=torch.tensor([source >= 0], dtype=torch.bool),
        ),
    )
    indices = torch.arange(length if is_prefill and save_g else 0, device=device, dtype=torch.long)
    meta._ascend_g_prefill_token_indices = indices
    slot_start = g_destination * base.mamba_block_size + start % base.mamba_block_size
    meta._ascend_g_prefill_slot_mapping = slot_start + indices
    if cache is not None:
        cache[key] = meta
    return meta


def has_private_gdn_prefill(context, layer_name):
    inputs = getattr(context, "kvb_gdn_inputs", None)
    private = getattr(context, "kvb_gdn_cache_write_limits", {})
    if inputs is None or not private:
        return False
    attn_metadata = getattr(context, "attn_metadata", None)
    if not isinstance(attn_metadata, dict):
        return False
    metadata = attn_metadata.get(layer_name)
    if not getattr(metadata, "is_all_mode", False) or getattr(metadata, "spec_state_indices_tensor", None) is not None:
        return False
    return any(
        rid in private and inputs["positions"][index] < inputs["prompt_lengths"][index]
        for index, rid in enumerate(inputs["request_ids"])
    )


def _log_kvb_gdn_execution(layer, request_id, composed, carried=(), *, context):
    """Record actual reused tokens; emit no per-layer diagnostics."""
    stats = getattr(context, "kvb_reuse_stats", None)
    if stats is None:
        return
    composed_tokens = sum(last - first for first, last in composed)
    carried_tokens = sum(last - first for first, last in carried)
    stats.setdefault("mamba", {}).setdefault(layer.prefix, {})[request_id] = composed_tokens + carried_tokens


def _log_kvb_gdn_plan(
    layer, request_id, start, length, block_size, segments, *, context, carried=(),
    packed_blocker="aligned_path", recompute_chain=False,
):
    """Report the dispatch path and token spans on the first GDN layer of TP rank zero."""
    if not logger.isEnabledFor(logging.DEBUG) or getattr(context, "kvb_reuse_log_rank", 0) != 0:
        return
    owner = getattr(context, "kvb_gdn_plan_log_owner", None)
    if owner is None:
        context.kvb_gdn_plan_log_owner = layer.prefix
    elif owner != layer.prefix:
        return
    step_end = start + length
    computed = [(first, last) for first, last, hit in segments if hit is None]
    reused = list(carried) + [
        (first, min(last, step_end)) for first, last, hit in segments if hit is not None
    ]
    packed = packed_blocker is None
    logger.debug(
        "KVB GDN PLAN request=%s layer=%s step=[%d,%d) block_size=%d "
        "core_calls=%d compute=%s reuse=%s packed_forwards=%d dense_forwards=%d packed_blocker=%s recompute_chain=%d",
        request_id, layer.prefix, start, step_end, block_size,
        0 if packed else len(computed), computed, reused, int(packed),
        1 if packed else len(computed), packed_blocker, int(recompute_chain),
    )


def prepare_fp32_cache_checkpoints(chunk_meta, metadata, state, transpose):
    """Route only publishable block boundaries to the unrounded state pool."""
    sources = getattr(metadata, "scatter_src_indices_tensor", None)
    destinations = getattr(metadata, "scatter_dst_slots_tensor", None)
    if state.dtype != torch.float32 or sources is None or not sources.numel():
        return chunk_meta, False
    if destinations is None or destinations.numel() != sources.numel():
        raise ValueError("GDN cache checkpoint scatter plan mismatch")
    context = get_forward_context()
    cache = getattr(context, "kvb_fp32_cache_checkpoint_slots", None)
    if cache is None:
        cache = context.kvb_fp32_cache_checkpoint_slots = {}
    count = chunk_meta.chunk_indices_chunk64.shape[0]
    key = (sources.data_ptr(), destinations.data_ptr(), count, state.device)
    if key not in cache:
        slots = torch.full((count,), -1, dtype=torch.int32, device=state.device)
        slots.scatter_(0, sources.long(), destinations.to(torch.int32))
        cache[key] = slots
    chunk_meta = copy(chunk_meta)
    chunk_meta.cache_checkpoint_slots = cache[key]
    chunk_meta.cache_checkpoint_states = state.transpose(-1, -2) if transpose else state
    return chunk_meta, True


def end_prefix_conv_snapshot(inputs, initial, end):
    """Materialize only the pre-convolution history window at a token count."""
    width = initial.shape[-2]
    if not 0 <= end <= inputs.shape[0]:
        raise ValueError("END convolution position is outside the compute span")
    first = max(0, end - width)
    window = inputs[first:end].to(initial.dtype)
    missing = width - window.shape[0]
    if missing:
        return torch.cat((initial[-missing:], window), dim=0)
    return window.clone()


def compose_reused_conv_history(hit, initial):
    history = hit["conv"][-1]
    length = hit["length"]
    if length < history.shape[-2]:
        return torch.cat((initial[length:], history[-length:]), dim=0)
    return history


def end_prefix_positions(context, positions, device):
    """Upload the same checkpoint plan once for all layers in this forward."""
    cache = getattr(context, "kvb_end_prefix_positions_cache", None)
    if cache is None:
        cache = context.kvb_end_prefix_positions_cache = {}
    key = (tuple(positions), torch.device(device))
    if key not in cache:
        host = torch.tensor(positions, dtype=torch.int32, device="cpu", pin_memory=key[1].type == "npu")
        cache[key] = host.to(device, non_blocking=True)
    return cache[key]


def prepare_end_prefix_checkpoint(layer, mixed_qkv, metadata, context, caches):
    """Attach a side output to ordinary/segmented GDN without splitting it."""
    targets = getattr(context, "kvb_end_prefix_targets", {})
    if not targets or not getattr(metadata, "is_all_mode", False) or not metadata.num_prefills:
        return metadata
    num_sequences = metadata.num_decodes + metadata.num_prefills
    span = getattr(metadata, "kvb_end_prefix_range", None)
    if span is not None:
        rid, start, length = span
        rows = [(0, rid, start, 0, length, metadata.kvb_segment_slots[0])]
    else:
        inputs = getattr(context, "kvb_gdn_inputs", None)
        if inputs is None:
            return metadata
        _, sources, initialized = get_kvb_gdn_host_metadata(context, metadata)
        rows = [
            (index, rid, inputs["positions"][index],
             *inputs["query_start_loc"][index:index + 2], sources[index] if initialized[index] else -1)
            for index, rid in enumerate(inputs["request_ids"])
            if metadata.num_decodes <= index < num_sequences
        ]
    selected = [(row, rid, target - start, begin, source)
                for row, rid, start, begin, end, source in rows
                if (target := targets.get(rid)) is not None and start < target <= start + end - begin]
    if not selected:
        return metadata
    conv, state, _ = caches
    transpose = layer.gqa_interleaved_layout
    shape = state.shape[1:] if not transpose else (*state.shape[1:-2], state.shape[-1], state.shape[-2])
    # The non-spec recurrent kernel indexes rows in the whole decode/prefill batch.
    snapshots = state.new_empty((num_sequences, *shape))
    positions = [-1] * num_sequences
    for row, rid, position, begin, source in selected:
        initial = conv[source] if source >= 0 else torch.zeros_like(conv[0])
        conv_snapshot = end_prefix_conv_snapshot(mixed_qkv[begin:], initial, position)
        ssm_snapshot = snapshots[row].transpose(-1, -2) if transpose else snapshots[row]
        context.kvb_end_prefix_states.setdefault(rid, {})[layer.prefix] = (conv_snapshot, ssm_snapshot)
        positions[row] = position
    metadata = copy(metadata)
    metadata.kvb_checkpoint_positions = end_prefix_positions(context, positions, mixed_qkv.device)
    metadata.kvb_checkpoint_states = snapshots
    return metadata


def prepare_recompute_checkpoints(layer, metadata, context, state, mixed_qkv=None, conv=None):
    targets = getattr(context, "kvb_recompute_targets", {})
    if not targets or not getattr(metadata, "is_all_mode", False) or not metadata.num_prefills:
        return metadata
    tiles, captures = [], []
    logical = getattr(context, "kvb_reuse_block_size", None)
    histories = {}
    span = getattr(metadata, "kvb_end_prefix_range", None)
    if span is not None:
        rows = ((0, *span, 0),)
    else:
        inputs = context.kvb_gdn_inputs
        starts = inputs["query_start_loc"]
        # Decode rows still occupy flattened tiles in the mixed-batch chunk kernel.
        decode_tiles = sum(triton.cdiv(starts[i + 1] - starts[i], 64) for i in range(metadata.num_decodes))
        tiles.extend([(-1, -1)] * decode_tiles)
        rows = (
            (i, rid, inputs["positions"][i], starts[i + 1] - starts[i], starts[i])
            for i, rid in enumerate(inputs["request_ids"])
            if metadata.num_decodes <= i < metadata.num_decodes + metadata.num_prefills
        )
    for row, rid, start, length, begin in rows:
        first_tile = len(tiles)
        tiles.extend([(-1, -1)] * triton.cdiv(length, 64))
        for cut in targets.get(rid, ()):
            if start < cut <= start + length:
                position = cut - start
                if logical and cut % logical == 0:
                    # Conv and SSM must describe the same endpoint. Capture
                    # pre-convolution input before the live cache is updated.
                    initial = conv[0]  # Only the shape and dtype are needed for a full window.
                    if position < initial.shape[-2]:
                        if span is not None:
                            source = metadata.kvb_segment_slots[0]
                        else:
                            _, sources, initialized = get_kvb_gdn_host_metadata(context, metadata)
                            source = sources[row] if initialized[row] else -1
                        initial = conv[source] if source >= 0 else torch.zeros_like(conv[0])
                    histories[rid, cut] = end_prefix_conv_snapshot(mixed_qkv[begin:], initial, position)
                tiles[first_tile + (position - 1) // 64] = position, len(captures)
                captures.append((rid, cut))
    if not captures:
        return metadata
    shape = state.shape[1:]
    transpose = layer.gqa_interleaved_layout
    if transpose:
        shape = (*shape[:-2], shape[-1], shape[-2])
    snapshots = state.new_empty((len(captures), *shape), dtype=torch.float32)
    for index, (rid, cut) in enumerate(captures):
        snapshot = snapshots[index].transpose(-1, -2) if transpose else snapshots[index]
        history = histories.get((rid, cut))
        context.kvb_recompute_states.setdefault(rid, {}).setdefault(cut, {})[layer.prefix] = (
            snapshot if history is None else (snapshot, history)
        )
    metadata = copy(metadata)
    layout = end_prefix_positions(context, [value for tile in tiles for value in tile], state.device).view(-1, 2)
    metadata.kvb_recompute_checkpoints = layout, snapshots
    return metadata


def run_segmented_gdn(layer, hidden_states, output, context, dense_forward, packed_forward=None):
    """Run original GDN kernels only on misses and compose all hit checkpoints."""
    layer_hits = context.kvb_gdn_meta.get(layer.prefix, {})
    if getattr(context, "kvb_gdn_cross_step_inputs", {}).get(layer.prefix) or any(
        span["destination_start"] % span["block_size"]
        or span.get("checkpoint_start", span["destination_start"]) != span["destination_start"]
        for spans in layer_hits.values() for span in spans
    ) or has_private_gdn_prefill(context, layer.prefix) or getattr(context, "kvb_end_prefix_targets", {}):
        return _run_gdn_with_block_offset_reuse(layer, hidden_states, output, context, dense_forward, packed_forward)
    inputs = context.kvb_gdn_inputs
    original = context.attn_metadata
    base = original[layer.prefix]
    conv, state, g = layer.kv_cache
    tables, sources, has_initial = get_kvb_gdn_host_metadata(context, base)
    output.zero_()
    try:
        for index, request_id in enumerate(inputs["request_ids"]):
            token_start, token_end = inputs["query_start_loc"][index : index + 2]
            position = inputs["positions"][index]
            is_prefill = position < inputs["prompt_lengths"][index]
            source = sources[index] if has_initial[index] else -1
            hits = layer_hits.get(request_id, ())
            composed = []
            segments = iter_compute_and_reuse_segments(
                position, token_end - token_start, base.mamba_block_size, hits,
            )
            if is_prefill and logger.isEnabledFor(logging.DEBUG):
                segments = list(segments)
                _log_kvb_gdn_plan(
                    layer, request_id, position, token_end - token_start,
                    base.mamba_block_size, segments, context=context,
                )
            for first, last, hit in segments:
                if hit is not None:
                    initial = state[source] if source >= 0 else torch.zeros_like(state[0])
                    slots = hit["destination_block_ids"]
                    restored = compose_reused_gdn_states(hit["states"], hit["log_decay"], initial)
                    state[slots] = restored.to(state.dtype)
                    conv[slots] = hit["conv"].to(conv.dtype)
                    g[slots] = hit["g"].to(g.dtype)
                    source = slots[-1]
                    composed.append((first, last))
                    continue
                destination = tables[index][first // base.mamba_block_size]
                meta = build_gdn_segment_metadata(
                    base,
                    context=context,
                    start=first,
                    length=last - first,
                    source=source,
                    destination=destination,
                    is_prefill=is_prefill,
                    device=hidden_states.device,
                    chunk_meta=(
                        get_kvb_gdn_segment_chunk_meta(context, last - first, g.shape[-1], hidden_states.device)
                        if is_prefill else None
                    ),
                )
                # chunk_gated_delta_rule also reads the FIRST layer metadata.
                context.attn_metadata = {layer.prefix: meta}
                meta.kvb_end_prefix_range = (request_id, first, last - first)
                begin = token_start + first - position
                dense_forward(hidden_states[begin : begin + last - first], output[begin : begin + last - first])
                source = destination
            _log_kvb_gdn_execution(
                layer, request_id, composed, context=context,
            )
    finally:
        context.attn_metadata = original


def needs_kvb_recompute_chain(segments, step_start):
    """Use the chain only when a head trim leaves multiple compute spans."""
    if not any(hit is not None and hit.get("recompute_until", 0) > step_start for _, _, hit in segments):
        return False
    return sum(hit is None for _, _, hit in segments) > 1


def build_kvb_chain_layout(segments, checkpoints):
    """Map packed 64-token tiles and cached jumps onto one recurrent row."""
    counts = [0]
    tiles, captures, jump_outputs = [], [], []
    previous_jump = 0
    for first, last, hit in segments:
        if hit is not None:
            jump_outputs.append(checkpoints.get(last, -1))
            continue
        length = last - first
        jumps = len(jump_outputs)
        tile_count = triton.cdiv(length, 64)
        chunk_captures = [[] for _ in range(tile_count)]
        for position, index in checkpoints.items():
            if first < position <= last:
                local = position - first
                chunk_captures[(local - 1) // 64].append((local, index))
        for tile in range(tile_count):
            tiles.extend((counts[-1], length, tile, previous_jump, jumps))
            previous_jump = jumps
        captures.extend(chunk_captures)
        counts.append(counts[-1] + length)
    layout = [len(captures), *tiles, previous_jump, len(jump_outputs)]
    width = max(map(len, captures), default=0)
    capture_layout = [
        value for tile in captures for point in tile + [(-1, -1)] * (width - len(tile)) for value in point
    ]
    return counts, layout, jump_outputs, capture_layout, width


# Sparse GDN uses original token positions for convolution and gap decay.
def capture_history(layer, context, raw, b, core, spans):
    """Capture only dense writable source rows, before gated normalization."""
    history = context.kvb_history
    if layer.prefix not in history["layers"]:
        return
    size = context.kvb_reuse_block_size
    for rid, first, end, offset in spans:
        for base in history["targets"].get(rid, ()):
            left, right = max(first, base), min(end, base + size)
            if left >= right:
                continue
            rows = slice(offset + left - first, offset + right - first)
            beta = b[rows].float().sigmoid().to(raw.dtype)
            data = torch.cat((raw[rows], beta, core[rows].flatten(1).to(raw.dtype)), dim=-1)
            parts = history["rows"].setdefault((rid, base), {}).setdefault(layer.prefix, [])
            parts.append((left, data))


def sparse_segments(segments, mask, start, plan=None):
    """Map packed compute rows onto the existing recurrent chain and its jumps."""
    if plan is not None and "segments" in plan:
        rows, template, dense = plan["segments"]
        current_hits = iter(hit for _, _, hit in segments if hit is not None)
        chain = []
        for first, end, mapping in template:
            hit = None
            if mapping is not None:
                hit = next(current_hits)
                hit["picked"], hit["packed_offset"], hit["index_plan"] = mapping
            chain.append((first, end, hit))
        return rows, chain, dense

    rows, chain, dense = [], [], []
    for first, end, hit in segments:
        if hit is None:
            dense.append((first, end, len(rows)))
            rows.extend(range(first - start, end - start))
            chain.append((first, end, None))
            continue
        picked = [i for i in range(first, end) if not mask[i - start]]
        if picked:
            if "history" not in hit:
                raise ValueError("GDN sparse positions require source history")
            hit["packed_offset"] = len(rows)
            rows.extend(i - start for i in picked)
            # A virtual row has no real checkpoint. The following jump owns
            # the corrected endpoint, even when every token was selected.
            chain.append((-len(picked), 0, None))
        hit["picked"] = picked
        chain.append((first, end, hit))
    if plan is not None:
        # Keep only offsets and index tensors. The state, gates, and history
        # in each hit always come from the current layer.
        template = []
        for first, end, hit in chain:
            mapping = None
            if hit is not None:
                hit["index_plan"] = {}
                mapping = (hit["picked"], hit.get("packed_offset", 0), hit["index_plan"])
            template.append((first, end, mapping))
        plan["segments"] = (rows, template, dense)
    return rows, chain, dense


def _conv4_map(hit, indices):
    """One history offset and three replacement selectors per true window."""
    plan = hit.get("index_plan", {})
    if "conv4" not in plan:
        first = hit["destination_start"]
        base = hit["checkpoint_start"]
        if first - base < 3:
            raise ValueError("GDN recompute head must cover the causal convolution history")
        # -1 means unchanged, 0..2 address the live state, 3+i addresses raw[i].
        lookup = {pos: 3 + i for i, pos in enumerate(hit["picked"])}
        lookup.update({first - 3 + i: i for i in range(3)})
        offsets = []
        for pos in hit["picked"]:
            offsets.append(pos - base - 3)
            offsets.extend(lookup.get(i, -1) for i in range(pos - 3, pos))
        end = first + hit["length"]
        for pos in range(end - 3, end):
            offsets.extend((pos - base, lookup.get(pos, -1), 0, 0))
        plan["conv4"] = indices(offsets)
    return plan["conv4"]


@triton.jit
def _conv4_value(Raw, Previous, src, old, col, mask, sr, sp, sc):
    if src < 0:
        value = old
    elif src < 3:
        value = tl.load(Previous + src * sp + col * sc, mask, 0.0).to(tl.float32)
    else:
        value = tl.load(Raw + (src - 3) * sr + col, mask, 0.0).to(tl.float32)
    return value


@triton.jit(do_not_specialize=["count"])
def _kvb_conv4_kernel(
    History, Raw, Previous, Map, Weight, Bias, Out, Tail,
    count, channels, sh, sr, sp, sc, sw, st,
    HAS_BIAS: tl.constexpr, ACTIVATE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < channels
    start = tl.load(Map + 4 * row).to(tl.int32)
    if row < count:
        old_sum = tl.full((BLOCK,), 0.0, tl.float32)
        new_sum = tl.full((BLOCK,), 0.0, tl.float32)
        for tap in tl.static_range(4):
            old = tl.load(History + (start + tap) * sh + col, mask, 0.0).to(tl.float32)
            if tap == 3:
                new = tl.load(Raw + row * sr + col, mask, 0.0).to(tl.float32)
            else:
                src = tl.load(Map + 4 * row + 1 + tap).to(tl.int32)
                new = _conv4_value(Raw, Previous, src, old, col, mask, sr, sp, sc)
            w = tl.load(Weight + col * sw + tap * st, mask, 0.0).to(tl.float32)
            old_sum += old * w
            new_sum += new * w
        if HAS_BIAS:
            bias = tl.load(Bias + col, mask, 0.0).to(tl.float32)
            old_sum += bias
            new_sum += bias
        if ACTIVATE:
            old_sum *= tl.sigmoid(old_sum)
            new_sum *= tl.sigmoid(new_sum)
        tl.store(Out + row * channels + col, old_sum, mask)
        tl.store(Out + (count + row) * channels + col, new_sum, mask)
    else:
        # A short continuation may retain one or two rows of Previous.
        src = tl.load(Map + 4 * row + 1).to(tl.int32)
        old = tl.load(History + start * sh + col, mask, 0.0).to(tl.float32)
        value = _conv4_value(Raw, Previous, src, old, col, mask, sr, sp, sc)
        tl.store(Tail + (row - count) * channels + col, value, mask)


def _launch_kvb_kernel(kernel, grid, disabled, name, *args):
    """Only a pre-launch compiler UB overflow is safe to retry on the reference path."""
    if disabled is not None and name in disabled:
        return False
    try:
        kernel[grid](*args)
    except Exception as exc:
        # Ascend's MLIRCompilationError is not exported by all Triton builds.
        if disabled is None or type(exc).__name__ != "MLIRCompilationError" or "ub overflow" not in str(exc).lower():
            raise
        disabled.add(name)
        logger.warning("KVB GDN %s compilation hit UB overflow, using reference path on this worker", name)
        return False
    return True


def _convolve_windows(layer, windows):
    weights = layer.conv1d.weight[:, 0, :].T.float()
    convolved = (windows.float() * weights).sum(dim=2)
    if layer.conv1d.bias is not None:
        convolved.add_(layer.conv1d.bias.float())
    if layer.activation:
        convolved = torch.nn.functional.silu(convolved)
    return convolved


def _fused_conv4(layer, hit, raw, previous, indices, disabled=None):
    count, channels = raw.shape
    history = hit["history"]
    weight, bias = layer.conv1d.weight, layer.conv1d.bias
    out = raw.new_empty((2, count, channels))
    tail = previous.new_empty((3, channels))
    # Four unrolled taps and both FP32 accumulators exceeded the 192 KiB
    # per-core UB at 1024 channels. Tile only channels, never token positions.
    block = 256
    if not _launch_kvb_kernel(
        _kvb_conv4_kernel, (count + 3, triton.cdiv(channels, block)), disabled, "conv4",
        history, raw, previous, _conv4_map(hit, indices), weight, bias if bias is not None else weight,
        out, tail, count, channels, history.stride(0), raw.stride(0), *previous.stride(),
        weight.stride(0), weight.stride(2), bias is not None, bool(layer.activation), block,
    ):
        # Earlier hits in this chain may already have convolved outputs.
        # Keep the same representation and the exact live tail for this hit.
        windows, tail = sparse_windows(hit, raw, previous, indices)
        out = _convolve_windows(layer, windows).to(raw.dtype)
    return out, tail


def sparse_windows(hit, raw, previous, indices):
    """Return old/new true convolution windows and the live tail for the next span."""
    width, channels = previous.shape
    first = hit["destination_start"]
    end = first + hit["length"]
    base = hit["checkpoint_start"]
    history = hit["history"][:, :channels]
    if first - base < width:
        raise ValueError("GDN recompute head must cover the causal convolution history")
    plan = hit.get("index_plan", {})
    if width not in plan:
        # Negative offsets come from the new live convolution state.
        offsets = [i - first for i in hit["picked"]]
        lookup = {i: width + row for row, i in enumerate(offsets)}
        local = [j for i in offsets for j in range(i - width, i + 1)]
        local.extend(range(end - first - width, end - first))
        dst, src = [], []
        for row, i in enumerate(local):
            replacement = width + i if i < 0 else lookup.get(i)
            if replacement is not None:
                dst.append(row)
                src.append(replacement)
        plan[width] = (
            indices([first - base + i for i in local]),
            indices(dst) if dst else None,
            indices(src) if src else None,
        )
    local_rows, dst_rows, src_rows = plan[width]
    old = history.index_select(0, local_rows)
    new = old
    if dst_rows is not None:
        new = old.clone()
        values = torch.cat((previous, raw), dim=0)
        new.index_copy_(0, dst_rows, values.index_select(0, src_rows))
    count = len(hit["picked"])
    size = count * (width + 1)
    windows = torch.stack((old[:size], new[:size])).view(2, count, width + 1, channels)
    return windows, new[size:].clone()


@triton.jit(do_not_specialize=["count", "length"])
def _kvb_gate_kernel(
    G, Cumulative, Selected, Correction, Fresh, OldAndTail,
    count, length, heads: tl.constexpr, BLOCK: tl.constexpr,
):
    # Each head owns one interval. The extra row holds only the trailing decay.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // heads
    head = i % heads
    active = row < count
    has_left = (row > 0) & (row <= count)
    right = tl.load(Selected + row, active, 0).to(tl.int32)
    right = tl.where(active, right, length - 1)
    left = tl.load(Selected + row - 1, has_left, 0).to(tl.int32)
    end = tl.load(Cumulative + right * heads + head, row <= count, 0.0)
    start = tl.load(Cumulative + left * heads + head, has_left, 0.0)
    gap = end - start
    saved = tl.load(G + right * heads + head, active, 0.0)
    correction = tl.load(Correction + i, active, 0.0)
    fresh = tl.load(Fresh + i, active, 0.0)
    tl.store(Fresh + i, fresh + gap, active)
    tl.store(OldAndTail + i, (saved - correction) + gap, row <= count)


def sparse_gates(hit, indices, key_dim, raw_g=None, disabled=None):
    """Return gaps, old gate, beta, core outputs and tail decay.

    With raw_g, update fresh gates in place and return the corrected old gate
    with gaps=None. The reference path leaves both additions to the caller.
    """
    first = hit["destination_start"]
    offset = first - hit["recompute_until"]
    g = hit["g"].reshape(-1, hit["g"].shape[-1])[offset : offset + hit["length"]].float()
    plan = hit.get("index_plan", {})
    if "gates" not in plan:
        plan["gates"] = (
            indices([i - first for i in hit["picked"]]),
            indices([i - hit["checkpoint_start"] for i in hit["picked"]]),
        )
    selected, history_rows = plan["gates"]
    heads = g.shape[-1]
    # Index the contiguous history before slicing. A sliced input may require
    # materializing every history row on the NPU even for very small masks.
    rows = hit["history"].index_select(0, history_rows)[:, hit["channels"] :]
    beta = rows[:, :heads]
    correction = torch.log1p(-beta.float() / key_dim)
    # Mask out selected terms before the cumulative sum to avoid catastrophic
    # cancellation around a selected token with a large negative log gate.
    cumulative = g.index_fill(0, selected, 0).cumsum(0)
    if raw_g is not None:
        # Each hit occupies consecutive, disjoint rows of the packed chain.
        # Keep the reference FP32 scan and log1p, fuse both gate updates and tail.
        count = len(hit["picked"])
        offset = hit["packed_offset"]
        result = g.new_empty((count + 1, heads))
        if _launch_kvb_kernel(
            _kvb_gate_kernel, (triton.cdiv(result.numel(), 256),), disabled, "gate",
            g.contiguous(), cumulative.contiguous(), selected, correction.contiguous(),
            raw_g[0, offset : offset + count], result, count, g.size(0), heads, 256,
        ):
            return None, result[:-1], beta, rows[:, heads:], result[-1]
    old_g = g.index_select(0, selected) - correction
    bounds = torch.cat((cumulative.new_zeros((1, g.shape[1])), cumulative.index_select(0, selected), cumulative[-1:]))
    intervals = bounds[1:] - bounds[:-1]
    if raw_g is not None:
        # Only this hit needs the update. Do not add gaps again to earlier hits.
        raw_g[0, offset : offset + count].add_(intervals[:-1])
        return None, old_g + intervals[:-1], beta, rows[:, heads:], intervals[-1]
    return intervals[:-1], old_g, beta, rows[:, heads:], intervals[-1]


def install_jump(hit, old_end, tail):
    """The chain computes new_end * D + (hist_end - old_end * D)."""
    decayed = old_end.float() * tail.exp()[:, None, None]
    if hit["partial"]:
        hit["continuation"]["old_initial"] = decayed
        clean = torch.zeros_like(decayed)
    else:
        clean = hit["source_states"][-1].float() - decayed
    hit["states"] = clean.unsqueeze(0)
    hit["log_decay"] = tail.unsqueeze(0)


def prepare_sparse_rows(layer, hits, projected, raw_g, indices, run_old, plan=None, profile=None, disabled=None):
    """Batch every old sparse row in a request into one segmented GDN call."""
    sparse = []
    for hit in hits:
        if "history" not in hit:
            continue
        hit["channels"] = projected.shape[-1]
        if not hit["picked"]:
            offset = hit["destination_start"] - hit["recompute_until"]
            logs = hit["g"].reshape(-1, hit["g"].shape[-1])
            tail = logs[offset : offset + hit["length"]].float().sum(0)
            install_jump(hit, hit["old_initial"], tail)
        else:
            sparse.append(hit)
    if not sparse:
        return None
    if plan is None:
        plan = {}
    if "sparse_rows" not in plan:
        lengths = tuple(len(hit["picked"]) for hit in sparse)
        rows = indices([hit["packed_offset"] + i for hit in sparse for i in range(len(hit["picked"]))])
        plan["sparse_rows"] = (lengths, rows)
    lengths, rows = plan["sparse_rows"]
    fused = "convolved" in sparse[0]
    key = "convolved" if fused else "windows"
    convolved = sparse[0].pop(key) if len(sparse) == 1 else torch.cat([hit.pop(key) for hit in sparse], dim=1)
    if not fused:
        convolved = _convolve_windows(layer, convolved)
    old, new = convolved.to(projected.dtype).unbind(0)
    projected.index_copy_(0, rows, new)
    if profile:
        profile.mark("gdn_conv_pack" if fused else "gdn_sparse_conv")
    fuse_gates = disabled is not None and "gate" not in disabled
    gates = [sparse_gates(hit, indices, layer.head_k_dim, raw_g if fuse_gates else None, disabled) for hit in sparse]
    old_gate, beta, outputs = (
        gates[0][1:4] if len(gates) == 1 else [torch.cat([entry[i] for entry in gates]) for i in range(1, 4)]
    )
    if not fuse_gates:
        gaps = gates[0][0] if len(gates) == 1 else torch.cat([entry[0] for entry in gates])
        raw_g[0].index_copy_(0, rows, raw_g[0].index_select(0, rows) + gaps)
        old_gate = old_gate + gaps
    initial = torch.stack([hit["old_initial"] for hit in sparse])
    if profile:
        profile.mark("gdn_fused_gates" if fuse_gates and "gate" not in disabled else "gdn_gates")
    old_outputs, states = run_old(old, old_gate[None], beta[None].contiguous(), initial, lengths)
    if profile:
        profile.mark("gdn_old_output")
    for hit, state, data in zip(sparse, states.unbind(0), gates):
        install_jump(hit, state, data[-1])
    return rows, outputs.view_as(old_outputs), old_outputs


def correct_outputs(result, correction):
    if correction is None:
        return
    rows, historical, old = correction
    delta = result.index_select(0, rows).float() - old.float()
    result.index_copy_(0, rows, (historical.float() + delta).to(result.dtype))


def _sparse_indices(context, device, offsets):
    cache = context.kvb_end_prefix_positions_cache
    key = ("selective", tuple(offsets), device)
    if key not in cache:
        host = torch.tensor(offsets, dtype=torch.long, device="cpu", pin_memory=device.type == "npu")
        cache[key] = host.to(device, non_blocking=True)
    return cache[key]


def run_selective_gdn(layer, context, index, rid, start, hidden, output, source, table, block_size, hits):
    """Write one live endpoint and any publishable checkpoints, in absolute coordinates."""
    profile = getattr(context, "kvb_profile", None)
    if profile:
        profile.mark("gdn_dispatch")
    conv, state, gates = layer.kv_cache
    stop = start + hidden.size(0)
    write_limit = context.kvb_gdn_cache_write_limits[rid]
    selective = context.kvb_selective
    mask = (selective["masks"] or {}).get(index)
    if mask is None:
        mask = [False] * hidden.size(0)
    segments = list(iter_compute_and_reuse_segments(
        start, hidden.size(0), block_size, hits, merge_compute_from=write_limit,
    ))
    # FA publishes a new mask object only when it shrinks this request.
    # Reuse immutable position plans until then, within this forward only.
    plans = selective.setdefault("gdn_plans", {})
    signature = (
        hidden.device,
        tuple(
            (first, last, None if hit is None else (hit["checkpoint_start"], "history" in hit))
            for first, last, hit in segments
        ),
    )
    cached = plans.get(index)
    if cached is None or cached[0] is not mask or cached[1] != signature:
        plan = {}
        plans[index] = (mask, signature, plan)
    else:
        plan = cached[2]
    rows, chain, dense = sparse_segments(segments, mask, start, plan)
    if "skipped" not in plan:
        plan["skipped"] = sum(mask)
        if len(rows) != len(mask) - plan["skipped"]:
            raise RuntimeError("GDN and FA disagree about the selective mask")
    cuts = context.kvb_recompute_targets.get(rid, ())
    target = context.kvb_end_prefix_targets.get(rid)
    publish = {end: (first, offset) for first, end, offset in dense if end <= write_limit}
    checkpoints = sorted({p for p in (*cuts, *publish, target) if p is not None and start < p <= stop})
    ids = {position: i for i, position in enumerate(checkpoints)}
    if profile:
        profile.mark("gdn_plan")
    if rows:
        if "row_ids" not in plan:
            plan["row_ids"] = _sparse_indices(context, hidden.device, rows)
        row_ids = plan["row_ids"]
        compact = hidden.index_select(0, row_ids)
        compact_out = torch.empty_like(compact)
        if profile:
            profile.mark("gdn_gather")
        final, tail, snapshots, sidecar = layer._forward_dense(
            compact, compact_out,
            kvb_chain=(chain, source, None, ids, bool(publish), True, plan),
            history_spans=[(rid, first, end, offset) for first, end, offset in dense],
        )
        output.index_copy_(0, row_ids, compact_out)
        if profile:
            profile.mark("gdn_scatter")
    else:
        # A tiny interval at the end of a step can have no surviving rows.
        final = state[source] if source >= 0 else torch.zeros_like(state[0])
        tail = conv[source] if source >= 0 else torch.zeros_like(conv[0])
        snapshots = {}
        for first, end, hit in chain:
            if "history" in hit:
                _, tail = sparse_windows(hit, tail[:0], tail, lambda x: _sparse_indices(context, hidden.device, x))
                offset = first - hit["recompute_until"]
                logs = hit["g"].reshape(-1, hit["g"].shape[-1])[offset:offset + end - first]
                install_jump(hit, hit["old_initial"], logs.float().sum(0))
            else:
                tail = compose_reused_conv_history(hit, tail)
            final = compose_reused_gdn_states(hit["states"], hit["log_decay"], final)[-1]
            snapshots[end] = (final, tail)
        if profile:
            profile.mark("gdn_no_rows")
    for end, (first, offset) in publish.items():
        slot = table[(end - 1) // block_size]
        state[slot].copy_(snapshots[end][0])
        conv[slot].copy_(snapshots[end][1])
        gates[slot, first % block_size:(end - 1) % block_size + 1].copy_(sidecar[offset:offset + end - first])
    for cut in cuts:
        if cut in snapshots:
            entry = snapshots[cut]
            if cut % context.kvb_reuse_block_size:
                entry = entry[0]
            context.kvb_recompute_states.setdefault(rid, {}).setdefault(cut, {})[layer.prefix] = entry
    if target in snapshots:
        ss, cc = snapshots[target]
        context.kvb_end_prefix_states.setdefault(rid, {})[layer.prefix] = (cc.clone(), ss.clone())
    slot = table[(stop - 1) // block_size]
    state[slot].copy_(final)
    conv[slot].copy_(tail)
    if profile:
        profile.mark("gdn_checkpoint")
    _log_kvb_gdn_execution(layer, rid, [(0, plan["skipped"])], context=context)



def _run_gdn_with_block_offset_reuse(layer, hidden_states, output, context, dense_forward, packed_forward=None):
    """Use scratch state until a writable target checkpoint is reached."""
    original = context.attn_metadata
    previous_work = getattr(context, "kvb_gdn_work_cache", None)
    base = original[layer.prefix]
    inputs = context.kvb_gdn_inputs
    layer_hits = context.kvb_gdn_meta.get(layer.prefix, {})
    incoming = getattr(context, "kvb_gdn_cross_step_inputs", {}).get(layer.prefix, {})
    conv, state, g = layer.kv_cache
    block_size = base.mamba_block_size
    tables, sources, initialized = get_kvb_gdn_host_metadata(context, base)
    cache_write_limits = getattr(context, "kvb_gdn_cache_write_limits", {})
    end_prefix_targets = getattr(context, "kvb_end_prefix_targets", {})
    resumed = getattr(context, "kvb_end_prefix_resumed", ())

    def capture(rid, end, recurrent_state, conv_state):
        if end == end_prefix_targets.get(rid):
            context.kvb_end_prefix_states.setdefault(rid, {})[layer.prefix] = (
                conv_state.clone(), recurrent_state.clone(),
            )

    def write_checkpoint(destination, recurrent_state, conv_state):
        state[destination].copy_(recurrent_state)
        conv[destination].copy_(conv_state)

    output.zero_()
    try:
        for index, rid in enumerate(inputs["request_ids"]):
            start = inputs["positions"][index]
            cache_write_limit = cache_write_limits.get(rid)
            private = cache_write_limit is not None
            begin, end = inputs["query_start_loc"][index : index + 2]
            if begin == end:
                continue
            is_prefill = start < inputs["prompt_lengths"][index]
            source = sources[index] if initialized[index] else -1
            table = tables[index]
            hits = layer_hits.get(rid, ())
            step_end = start + end - begin
            if hits and getattr(context, "kvb_selective", None) is not None:
                run_selective_gdn(layer, context, index, rid, start, hidden_states[begin:end], output[begin:end],
                                  source, table, block_size, hits)
                continue
            cross_step_state = incoming.get(rid)
            carry_end = (
                cross_step_state["destination_start"] + cross_step_state["length"]
                if cross_step_state is not None else start
            )
            compute_start = min(step_end, max(start, carry_end))
            composed = []
            carried = [(start, compute_start)] if compute_start > start else []
            # Validate the complete execution plan before modifying any cache.
            segments = list(iter_compute_and_reuse_segments(
                compute_start, step_end - compute_start, block_size, hits, allow_ahead=True,
                allow_unaligned_ahead=rid in resumed and private and cache_write_limit <= start,
                merge_compute_from=cache_write_limit if is_prefill else None,
            ))
            end_prefix = end_prefix_targets.get(rid)
            split_at = set()
            if rid in resumed and start % block_size and not private:
                split_at.add((start // block_size + 1) * block_size)
            if split_at:
                split_segments = []
                for first, last, hit in segments:
                    bounds = [first, *sorted(p for p in split_at if hit is None and first < p < last), last]
                    split_segments.extend((a, b, hit) for a, b in zip(bounds, bounds[1:]))
                segments = split_segments
            if (
                packed_forward is not None and is_prefill and private
                and state.dtype == torch.float32 and needs_kvb_recompute_chain(segments, start)
            ):
                _log_kvb_gdn_plan(
                    layer, rid, start, end - begin, block_size, segments,
                    context=context, carried=carried, packed_blocker=None, recompute_chain=True,
                )
                computed = [(a, b) for a, b, hit in segments if hit is None]
                pieces = [hidden_states[begin + a - start : begin + b - start] for a, b in computed]
                packed = torch.cat(pieces) if len(pieces) > 1 else pieces[0]
                packed_output = output.new_empty((packed.shape[0], *output.shape[1:]))
                publish = {last: table[(last - 1) // block_size] for _, last in computed if last <= cache_write_limit}
                cuts = getattr(context, "kvb_recompute_targets", {}).get(rid, ())
                capture_positions = sorted({
                    position for position in (*publish, *cuts, end_prefix) if position is not None
                    and any(a < position <= b if hit is None else position == b for a, b, hit in segments)
                })
                checkpoint_indices = {position: i for i, position in enumerate(capture_positions)}
                initial = None if cross_step_state is None else cross_step_state["layers"][layer.prefix]
                final_state, final_conv, snapshots, sidecar_g = packed_forward(
                    packed, packed_output, kvb_chain=(segments, source, initial, checkpoint_indices, bool(publish)),
                )
                cursor = 0
                for first, last in computed:
                    length = last - first
                    output[begin + first - start : begin + last - start].copy_(packed_output[cursor : cursor + length])
                    if last in publish:
                        write_checkpoint(publish[last], *snapshots[last])
                        g[publish[last], first % block_size : (last - 1) % block_size + 1].copy_(
                            sidecar_g[cursor : cursor + length]
                        )
                    cursor += length
                for cut in cuts:
                    if cut in snapshots:
                        logical = getattr(context, "kvb_reuse_block_size", None)
                        context.kvb_recompute_states.setdefault(rid, {}).setdefault(cut, {})[layer.prefix] = (
                            snapshots[cut] if logical and cut % logical == 0 else snapshots[cut][0]
                        )
                if end_prefix in snapshots:
                    capture(rid, end_prefix, *snapshots[end_prefix])
                elif initial is not None:
                    capture(rid, carry_end, initial["state"], initial["conv"])
                working_end = segments[-1][1]
                if working_end == step_end:
                    write_checkpoint(table[(step_end - 1) // block_size], final_state, final_conv)
                next_step = (segments[-1][2] or {}).get("next_step_state")
                if next_step is not None:
                    next_step["layers"][layer.prefix]["state"].copy_(final_state)
                    next_step["layers"][layer.prefix]["conv"].copy_(final_conv)
                    next_step["completed_layer_names"].add(layer.prefix)
                if cross_step_state is not None and (working_end == step_end or next_step is not None or publish):
                    cross_step_state["consumed_layer_names"].add(layer.prefix)
                composed = [(a, min(b, step_end)) for a, b, hit in segments if hit is not None]
                _log_kvb_gdn_execution(layer, rid, composed, carried, context=context)
                continue
            packed_blocker = None
            if packed_forward is None or not is_prefill:
                packed_blocker = "unsupported_forward"
            elif cross_step_state is not None:
                packed_blocker = "cross_step_input"
            elif not private or cache_write_limit > start:
                packed_blocker = "publishable_checkpoints"
            elif (
                len(segments) < 3
                or segments[0][2] is not None
                or segments[-1][2] is not None
                or any(hit is None for _, _, hit in segments[1:-1])
            ):
                packed_blocker = "miss_hit_layout"
            elif any("next_step_state" in hit for _, _, hit in segments[1:-1]):
                packed_blocker = "cross_step_output"
            if is_prefill:
                _log_kvb_gdn_plan(
                    layer, rid, start, end - begin, block_size, segments,
                    context=context, carried=carried, packed_blocker=packed_blocker,
                )
            if packed_blocker is None:
                hit_start, hit_end = segments[1][0], segments[-2][1]
                packed_hits = tuple(hit for _, _, hit in segments[1:-1])
                left_end = begin + hit_start - start
                right_begin = begin + hit_end - start
                lengths = (left_end - begin, end - right_begin)
                packed = torch.cat((hidden_states[begin:left_end], hidden_states[right_begin:end]))
                packed_output = output.new_empty((sum(lengths), *output.shape[1:]))
                checkpoint = None
                if end_prefix is not None and end_prefix != step_end:
                    if start < end_prefix <= hit_start:
                        checkpoint = (rid, 0, end_prefix - start)
                    elif hit_end <= end_prefix <= step_end:
                        checkpoint = (rid, 1, end_prefix - hit_end)
                    else:
                        for hit_index, hit in enumerate(packed_hits):
                            if end_prefix == hit["destination_start"] + hit["length"]:
                                checkpoint = (rid, "reuse", hit_index)
                                break
                final_state, final_conv = packed_forward(
                    packed, packed_output, kvb_pair=(lengths, source, packed_hits),
                    **({"kvb_checkpoint": checkpoint} if checkpoint is not None else {}),
                )
                output[begin:left_end].copy_(packed_output[:lengths[0]])
                output[right_begin:end].copy_(packed_output[lengths[0]:])
                write_checkpoint(table[(step_end - 1) // block_size], final_state, final_conv)
                capture(rid, step_end, final_state, final_conv)
                _log_kvb_gdn_execution(layer, rid, [(hit_start, hit_end)], context=context)
                continue
            conv_work = torch.empty_like(conv[:1])
            state_work = torch.empty_like(state[:1])
            has_initial = False
            if cross_step_state is not None:
                state_work[0].copy_(cross_step_state["layers"][layer.prefix]["state"])
                conv_work[0].copy_(cross_step_state["layers"][layer.prefix]["conv"])
                has_initial = True
                capture(rid, carry_end, state_work[0], conv_work[0])
            elif source >= 0:
                state_work[0].copy_(state[source])
                conv_work[0].copy_(conv[source])
                has_initial = True
            else:
                conv_work.zero_()
                state_work.zero_()
            # Source slots may include the pool slot used for this step's input.
            # Capture that input above BEFORE installing historical checkpoints.
            shifted_hits = () if private else [
                hit for hit in hits if hit.get("checkpoint_start", hit["destination_start"]) % block_size
            ]
            protected_state_slot_ids = {slot for hit in shifted_hits for slot in hit["destination_block_ids"]}
            if segments and not private:
                _, final_last, final_hit = segments[-1]
                if (final_hit is not None and final_last % block_size and "next_step_state" not in final_hit) or (
                    final_hit is None and table[(final_last - 1) // block_size] in protected_state_slot_ids
                ):
                    raise ValueError("KVB shifted reuse must finish at a writable block checkpoint")
            for hit in shifted_hits:
                slots = hit["destination_block_ids"]
                state[slots] = hit["source_states"].to(state.dtype)
                conv[slots] = hit["conv"].to(conv.dtype)
            context.kvb_gdn_work_cache = (conv_work, state_work, g)
            if cross_step_state is not None and not private:
                positions = torch.arange(start, compute_start, device=g.device, dtype=torch.long)
                physical = base.block_table_2d[index].index_select(0, positions // block_size).long()
                offset = start - cross_step_state["destination_start"]
                g[physical, positions % block_size] = cross_step_state["layers"][layer.prefix]["g"][
                    offset : offset + compute_start - start
                ].to(g.dtype)
            saved_continuation = False
            for first, last, hit in segments:
                if hit is not None:
                    publish_hit = not private and hit.get("checkpoint_start", first) % block_size == 0
                    states, log_decay = hit["states"], hit["log_decay"]
                    if not publish_hit:
                        states, log_decay = states[-1:], log_decay[-1:]
                    restored = compose_reused_gdn_states(states, log_decay, state_work[0])
                    state_work[0].copy_(restored[-1])
                    conv_work[0].copy_(compose_reused_conv_history(hit, conv_work[0]))
                    has_initial = True
                    capture(rid, last, state_work[0], conv_work[0])
                    if publish_hit:
                        slots = hit["destination_block_ids"]
                        state[slots] = restored.to(state.dtype)
                        conv[slots] = hit["conv"].to(conv.dtype)
                        if hit["length"] < conv_work.shape[-2]:
                            conv[slots[-1]].copy_(conv_work[0])
                        saved_continuation = True
                    # g belongs to target TOKEN positions, not source-state slots.
                    actual_last = min(last, step_end)
                    if not private:
                        positions = torch.arange(first, actual_last, device=g.device, dtype=torch.long)
                        physical = base.block_table_2d[index].index_select(0, positions // block_size).long()
                        g[physical, positions % block_size] = (
                            hit["g"].reshape(-1, g.shape[-1])[: actual_last - first].to(g.dtype)
                        )
                    if "next_step_state" in hit:
                        next_step_state = hit["next_step_state"]
                        next_step_state["layers"][layer.prefix]["state"].copy_(state_work[0])
                        next_step_state["layers"][layer.prefix]["conv"].copy_(conv_work[0])
                        next_step_state["completed_layer_names"].add(layer.prefix)
                        saved_continuation = True
                    composed.append((first, actual_last))
                    continue
                destination = table[(last - 1) // block_size]
                publish = cache_write_limit is None or last <= cache_write_limit
                meta = build_gdn_segment_metadata(
                    base,
                    context=context,
                    start=first,
                    length=last - first,
                    source=0 if has_initial else -1,
                    destination=0,
                    is_prefill=is_prefill,
                    device=hidden_states.device,
                    chunk_meta=(
                        get_kvb_gdn_segment_chunk_meta(context, last - first, g.shape[-1], hidden_states.device)
                        if is_prefill else None
                    ),
                    save_g=publish,
                    g_destination=destination if publish else None,
                )
                context.attn_metadata = {layer.prefix: meta}
                meta.kvb_end_prefix_range = (rid, first, last - first)
                token = begin + first - start
                dense_forward(hidden_states[token : token + last - first], output[token : token + last - first])
                has_initial = True
                capture(rid, last, state_work[0], conv_work[0])
                if publish and destination not in protected_state_slot_ids:
                    write_checkpoint(destination, state_work[0], conv_work[0])
                    saved_continuation = True
            if private:
                # Keep only the live endpoint for the next step/decode. An
                # ahead composition remains solely in its continuation buffer
                # until scheduled tokens catch up to that endpoint.
                working_end = segments[-1][1] if segments else carry_end
                if working_end == step_end:
                    write_checkpoint(table[(step_end - 1) // block_size], state_work[0], conv_work[0])
                    saved_continuation = True
            if cross_step_state is not None and saved_continuation:
                cross_step_state["consumed_layer_names"].add(layer.prefix)
            _log_kvb_gdn_execution(layer, rid, composed, carried, context=context)
    finally:
        context.attn_metadata = original
        context.kvb_gdn_work_cache = previous_work


class AscendGatedDeltaNetAttention(GatedDeltaNetAttention):
    def __init__(
        self,
        config,
        vllm_config,
        prefix: str = "",
        create_in_proj_qkvz: bool = True,
        gqa_interleaved_layout: bool = False,
    ) -> None:
        super().__init__(
            config=config,
            vllm_config=vllm_config,
            prefix=prefix,
            create_in_proj_qkvz=create_in_proj_qkvz,
            gqa_interleaved_layout=gqa_interleaved_layout,
        )
        # Import lazily to avoid a platform-patch <-> custom-op import cycle.
        from vllm_ascend.patch.platform.patch_mamba_config import (
            _qwen35_g_cache_enabled,
        )

        self._save_g_to_kv_cache = _qwen35_g_cache_enabled(vllm_config)

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        state_shapes = super().get_state_shape()
        if not getattr(self, "_save_g_to_kv_cache", False):
            return state_shapes

        g_shape = (
            self.cache_config.mamba_block_size,
            self.num_v_heads // self.tp_size,
        )
        return (*state_shapes, g_shape)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        state_dtypes = super().get_state_dtype()
        if not getattr(self, "_save_g_to_kv_cache", False):
            return state_dtypes
        return (*state_dtypes, torch.float32)

    def _save_prefill_g(
        self,
        g: torch.Tensor,
        token_indices: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        beta: torch.Tensor | None = None,
    ) -> None:
        """Write per-token log decay for scheduler-prefill rows only."""
        if len(self.kv_cache) != 3:
            raise RuntimeError(
                "Qwen3.5 g KV cache expects exactly three Mamba states."
            )

        g_cache = self.kv_cache[2]
        indices = token_indices.to(dtype=torch.long)
        g_prefill = g.squeeze(0).index_select(0, indices)
        if beta is not None:
            beta_prefill = beta.squeeze(0).index_select(0, indices)
            g_prefill = kvb_sidecar_log_decay(g_prefill, beta_prefill, self.head_k_dim)
        slots = slot_mapping.to(dtype=torch.long)

        block_size = g_cache.shape[1]
        valid = (slots >= 0) & (slots < g_cache.shape[0] * block_size)
        physical_blocks = slots[valid] // block_size
        block_offsets = slots[valid] % block_size

        # Sidecar only: the recurrent path below still consumes the original g.
        g_cache[physical_blocks, block_offsets] = g_prefill[valid].to(
            dtype=g_cache.dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        context = get_forward_context()
        if (
            getattr(context, "kvb_gdn_meta", {}).get(self.prefix)
            or getattr(context, "kvb_gdn_cross_step_inputs", {}).get(self.prefix)
            or has_private_gdn_prefill(context, self.prefix)
        ):
            run_segmented_gdn(
                self,
                hidden_states,
                output,
                context,
                lambda hidden, out: self._forward_dense(hidden, out, segmented=True),
                packed_forward=None if self.gqa_interleaved_layout else self._forward_dense,
            )
            # Save eligible requests after their computed checkpoints are ready.
            maybe_save_kv_layer_to_connector("", [])
            return
        self._forward_dense(hidden_states, output)
        inputs = getattr(context, "kvb_gdn_inputs", None)
        if inputs is not None:
            for index, request_id in enumerate(inputs["request_ids"]):
                begin, end = inputs["query_start_loc"][index : index + 2]
                if end > begin:
                    _log_kvb_gdn_execution(
                        self, request_id, [], context=context,
                    )

    def _forward_dense(self, hidden_states, output, *, segmented=False, kvb_pair=None, kvb_checkpoint=None,
                       kvb_chain=None, history_spans=None):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        context = get_forward_context()
        profile = getattr(context, "kvb_profile", None)
        if profile and kvb_chain is None:
            profile.mark("gdn_dispatch")
        if not self.gqa_interleaved_layout:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            num_tokens = mixed_qkvz.size(0)
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            ba, _ = self.in_proj_ba(hidden_states)
            b, a = ba.chunk(2, dim=-1)

            b = b.contiguous()
            a = a.contiguous()
        else:
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
            num_tokens = projected_states_qkvz.size(0)

            mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
                projected_states_qkvz,
                projected_states_ba,
                triton.cdiv(self.num_k_heads, self.tp_size),
                triton.cdiv(self.num_v_heads, self.tp_size),
                self.head_k_dim,
                self.head_v_dim,
            )

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Note: we should not use torch.empty here like other attention backends,
        # see discussions in https://github.com/vllm-project/vllm/pull/28182
        if profile:
            profile.mark("gdn_in_proj")
        if kvb_chain is not None:
            core_attn_out, chain_result = self._forward_kvb_chain(mixed_qkv, b, a, *kvb_chain)
        elif kvb_pair is not None:
            core_attn_out, final_state, final_conv = self._forward_kvb_pair(
                mixed_qkv, b, a, *kvb_pair, checkpoint=kvb_checkpoint,
            )
        else:
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if segmented:
                self._forward_core(mixed_qkv, b, a, core_attn_out)
            else:
                torch.ops.vllm.gdn_attention_core(mixed_qkv, b, a, core_attn_out, self.prefix)

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        if profile:
            profile.mark("gdn_dense_core" if kvb_chain is None else "gdn_chain_finish")
        if getattr(context, "kvb_history", None) is not None:
            if history_spans is None and kvb_chain is None and kvb_pair is None:
                span = getattr(context.attn_metadata[self.prefix], "kvb_end_prefix_range", None)
                if span is not None:
                    rid, first, count = span
                    history_spans = [(rid, first, first + count, 0)]
                elif not segmented:
                    inputs = context.kvb_gdn_inputs
                    starts = inputs["query_start_loc"]
                    history_spans = [
                        (rid, pos, pos + starts[i + 1] - starts[i], starts[i])
                        for i, (rid, pos) in enumerate(zip(inputs["request_ids"], inputs["positions"]))
                    ]
            if history_spans:
                capture_history(self, context, mixed_qkv, b, core_attn_out, history_spans)
        if not segmented and kvb_pair is None and kvb_chain is None:
            maybe_save_kv_layer_to_connector("", [])
        if profile:
            profile.mark("gdn_history_save")
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        if profile:
            profile.mark("gdn_norm")
        output[:num_tokens], _ = self.out_proj(core_attn_out)
        if profile:
            profile.mark("gdn_out_proj")
        if kvb_chain is not None:
            return chain_result
        if kvb_pair is not None:
            return final_state, final_conv

    def _run_old_sparse(self, projected, log_gate, beta, initial, lengths):
        context = get_forward_context()
        profile = getattr(context, "kvb_profile", None)
        q, k, v = self.rearrange_mixed_qkv(projected)
        q, k, v = chunk_l2norm_fwd(q.contiguous()), chunk_l2norm_fwd(k.contiguous()), v.contiguous()
        meta = get_kvb_gdn_segment_chunk_meta(context, lengths, v.shape[-2], v.device)
        g, _, w, u = prepare_chunk_gdn_wy(k, v, log_gate, beta, meta.cu_seqlens, meta)
        if profile:
            profile.mark("gdn_old_wy")
        h, v_new, states = chunk_gated_delta_rule_fwd_h(
            k, w, u, g, initial_state=initial, output_final_state=True, state_dtype=torch.float32,
            cu_seqlens=meta.cu_seqlens, chunk_indices=meta.chunk_indices_chunk64,
            chunk_offsets=meta.chunk_offsets_chunk64,
        )
        if profile:
            profile.mark("gdn_old_state")
        out = chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g, scale=k.shape[-1] ** -0.5,
            cu_seqlens=meta.cu_seqlens, chunk_offsets=meta.chunk_offsets_chunk64,
        )
        return out.squeeze(0), states

    def _forward_kvb_chain(
        self, mixed_qkv, b, a, segments, source, initial, checkpoints, save_g, sparse=False, plan=None
    ):
        context = get_forward_context()
        profile = getattr(context, "kvb_profile", None)
        conv, state, _ = self.kv_cache

        def indices(offsets):
            return _sparse_indices(context, mixed_qkv.device, offsets)

        if plan is None:
            plan = {}
        if "layout" not in plan:
            plan["layout"] = build_kvb_chain_layout(segments, checkpoints)
        counts, layout, jump_outputs, capture_layout, width = plan["layout"]
        if initial is not None:
            conv_history, recurrent = initial["conv"], initial["state"].unsqueeze(0)
        elif source >= 0:
            conv_history, recurrent = conv[source], state[source : source + 1]
        else:
            conv_history, recurrent = torch.zeros_like(conv[0]), None
        lengths = tuple(end - start for start, end in zip(counts, counts[1:]))
        conv_inputs, initial_modes, conv_captures, hits = [], [], {}, []
        has_conv_history = initial is not None or source >= 0
        dense_offsets = [0]
        dense_indices = [] if sparse and "dense_rows" not in plan else None
        fuse = (
            sparse and getattr(context, "kvb_fused_gdn", False) and mixed_qkv.device.type == "npu"
            and conv.shape[-2] == 3 and self.conv1d.weight.shape[-1] == 4
            and mixed_qkv.stride(-1) == 1 and (self.conv1d.bias is None or self.conv1d.bias.is_contiguous())
            and all(
                hit["history"].stride(-1) == 1 and hit["history"].dtype == mixed_qkv.dtype
                for _, _, hit in segments if hit and "history" in hit
            )
        )
        disabled = context.kvb_selective.setdefault("disabled_kernels", set()) if fuse else None
        fuse_conv = disabled is not None and "conv4" not in disabled
        row = 0
        for first, last, hit in segments:
            if hit is not None:
                hits.append(hit)
                if sparse and "history" in hit:
                    picked = len(hit["picked"])
                    preceding = conv_history
                    offset = hit.get("packed_offset", 0)
                    raw = mixed_qkv[offset : offset + picked]
                    if picked and fuse_conv:
                        if profile:
                            profile.mark("gdn_windows_layout")
                        hit["convolved"], conv_history = _fused_conv4(self, hit, raw, preceding, indices, disabled)
                        if profile:
                            profile.mark("gdn_sparse_conv" if "conv4" in disabled else "gdn_fused_conv")
                    else:
                        hit["windows"], conv_history = sparse_windows(hit, raw, preceding, indices)
                else:
                    conv_history = compose_reused_conv_history(hit, conv_history)
                has_conv_history = True
                if last in checkpoints:
                    conv_captures[last] = conv_history
                continue
            if sparse and first < 0:
                # Virtual rows only participate in the WY/SSM chain. Their
                # convolution is computed from true windows at the next jump.
                row += 1
                continue
            raw = mixed_qkv[counts[row] : counts[row + 1]]
            if sparse:
                if dense_indices is not None:
                    dense_indices.extend(range(counts[row], counts[row + 1]))
                dense_offsets.append(dense_offsets[-1] + last - first)
            conv_inputs.append(conv_history)
            initial_modes.append(int(has_conv_history))
            for position in checkpoints:
                if first < position < last:
                    conv_captures[position] = end_prefix_conv_snapshot(raw, conv_history, position - first)
            conv_history = end_prefix_conv_snapshot(raw, conv_history, last - first)
            if last in checkpoints:
                conv_captures[last] = conv_history
            has_conv_history = True
            row += 1
        if profile:
            profile.mark("gdn_windows_layout")
        if conv_inputs:
            conv_work = torch.stack(conv_inputs)
            weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            if dense_indices is not None:
                plan["dense_rows"] = indices(dense_indices) if len(dense_indices) != mixed_qkv.size(0) else None
            dense_rows = plan.get("dense_rows")
            convolved = torch.ops._C_ascend.npu_causal_conv1d_custom(
                mixed_qkv if dense_rows is None else mixed_qkv.index_select(0, dense_rows),
                weights.transpose(0, 1), conv_state=conv_work, bias_opt=self.conv1d.bias,
                query_start_loc_opt=tuple(dense_offsets if sparse else counts),
                cache_indices_opt=tuple(range(len(conv_inputs))),
                initial_state_mode_opt=tuple(initial_modes), num_accepted_tokens_opt=[],
                activation_mode=int(bool(self.activation)), pad_slot_id=PAD_SLOT_ID, run_mode=0,
            )
            if dense_rows is None:
                mixed_qkv = convolved
            else:
                mixed_qkv = torch.empty_like(mixed_qkv).index_copy_(0, dense_rows, convolved)
        else:
            # A continuation may contain sparse rows exclusively.
            mixed_qkv = torch.empty_like(mixed_qkv)
        raw_g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
        if profile:
            profile.mark("gdn_dense_conv_gate")
        correction = None
        if sparse:
            correction = prepare_sparse_rows(
                self, hits, mixed_qkv, raw_g, indices, self._run_old_sparse, plan, profile, disabled,
            )
            if profile:
                profile.mark("gdn_jump")
        q, k, v = self.rearrange_mixed_qkv(mixed_qkv)
        q, k, v = chunk_l2norm_fwd(q.contiguous()), chunk_l2norm_fwd(k.contiguous()), v.contiguous()
        meta = get_kvb_gdn_segment_chunk_meta(context, lengths, v.shape[-2], v.device)
        g, _, w, u = prepare_chunk_gdn_wy(k, v, raw_g, beta, meta.cu_seqlens, meta)
        if profile:
            profile.mark("gdn_new_wy")
        tile_layout = end_prefix_positions(context, layout, state.device)
        clean = torch.cat([hit["states"][-1:] for hit in hits]) if hits else state[:0]
        decay = (
            torch.cat([hit["log_decay"][-1:] for hit in hits]).exp()
            if hits else state.new_empty((0, state.shape[1]))
        )
        snapshots = state.new_empty((len(checkpoints), *state.shape[1:])) if checkpoints else None
        recompute = None
        if width:
            capture_tiles = end_prefix_positions(context, capture_layout, state.device).view(-1, 2 * width)
            recompute = (capture_tiles, snapshots)
        jump_captures = None
        if any(index >= 0 for index in jump_outputs):
            jump_captures = end_prefix_positions(context, jump_outputs, state.device)
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k, w, u, g, initial_state=recurrent, output_final_state=True, state_dtype=state.dtype,
            cu_seqlens=meta.cu_seqlens, chunk_indices=meta.chunk_indices_chunk64,
            chunk_offsets=meta.chunk_offsets_chunk64, recompute_checkpoints=recompute,
            chain=(tile_layout, clean, decay, jump_captures, snapshots),
        )
        if profile:
            profile.mark("gdn_new_state")
        result = chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g, scale=k.shape[-1] ** -0.5,
            cu_seqlens=meta.cu_seqlens, chunk_offsets=meta.chunk_offsets_chunk64,
        )
        if profile:
            profile.mark("gdn_new_output")
        correct_outputs(result.squeeze(0), correction)
        if profile:
            profile.mark("gdn_correct")
        captured = {position: (snapshots[index], conv_captures[position]) for position, index in checkpoints.items()}
        final_conv = conv_work[-1] if conv_inputs and segments[-1][2] is None else conv_history
        if segments[-1][1] in captured:
            captured[segments[-1][1]] = (final_state[0], final_conv)
        sidecar_g = raw_g
        if save_g and getattr(context, "kvb_beta_correction", False):
            sidecar_g = kvb_sidecar_log_decay(raw_g, beta, self.head_k_dim)
        return result.squeeze(0), (final_state[0], final_conv, captured, sidecar_g.squeeze(0))

    def _forward_kvb_pair(self, mixed_qkv, b, a, lengths, source, hits, *, checkpoint=None):
        """Batch two private misses around a contiguous run of hits."""
        context = get_forward_context()
        conv, state, _ = self.kv_cache
        left, right = lengths
        conv_work = conv.new_empty((2, *conv.shape[1:]))
        if source >= 0:
            conv_work[0].copy_(conv[source])
        conv_work[1].copy_(hits[-1]["conv"][-1])
        checkpoint_state = checkpoint_conv = None
        if checkpoint is not None:
            _, side, position = checkpoint
            if side == "reuse":
                checkpoint_conv = hits[position]["conv"][-1].clone()
            else:
                side_inputs = mixed_qkv[:left] if side == 0 else mixed_qkv[left:]
                initial_conv = conv_work[side] if side == 1 or source >= 0 else torch.zeros_like(conv[0])
                checkpoint_conv = end_prefix_conv_snapshot(side_inputs, initial_conv, position)
            checkpoint_state = state.new_empty((1, *state.shape[1:]))

        def checkpoint_args(side):
            if checkpoint is None or checkpoint[1] != side or checkpoint[2] in (0, lengths[side]):
                return {}
            return {
                "checkpoint_positions": end_prefix_positions(context, [checkpoint[2]], state.device),
                "checkpoint_states": checkpoint_state,
            }
        weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        mixed_qkv = torch.ops._C_ascend.npu_causal_conv1d_custom(
            mixed_qkv, weights.transpose(0, 1),
            conv_state=conv_work, bias_opt=self.conv1d.bias,
            query_start_loc_opt=(0, left, left + right),
            cache_indices_opt=(0, 1),
            initial_state_mode_opt=(int(source >= 0), 1),
            num_accepted_tokens_opt=[],
            activation_mode=int(bool(self.activation)), pad_slot_id=PAD_SLOT_ID, run_mode=0,
        )
        q, k, v = self.rearrange_mixed_qkv(mixed_qkv)
        g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
        q, k, v = chunk_l2norm_fwd(q.contiguous()), chunk_l2norm_fwd(k.contiguous()), v.contiguous()
        meta = get_kvb_gdn_segment_chunk_meta(context, lengths, v.shape[-2], v.device)
        g, _, w, u = prepare_chunk_gdn_wy(k, v, g, beta, meta.cu_seqlens, meta)
        left_chunks = triton.cdiv(left, 64)
        num_chunks = left_chunks + triton.cdiv(right, 64)
        h = k.new_empty((1, num_chunks, v.shape[-2], k.shape[-1], v.shape[-1]))
        v_new = torch.empty_like(u)
        initial = state[source:source + 1].contiguous() if source >= 0 else None
        _, _, boundary = chunk_gated_delta_rule_fwd_h(
            k[:, :left], w[:, :left], u[:, :left], g[:, :left],
            initial_state=initial, output_final_state=True, state_dtype=state.dtype,
            out=(h[:, :left_chunks], v_new[:, :left]),
            **checkpoint_args(0),
        )
        if checkpoint is not None and checkpoint[1] == 0 and checkpoint[2] == left:
            checkpoint_state.copy_(boundary)
        # Worker metadata describes each hit block separately. Preserve the
        # same composition order and state dtype as the segmented fallback.
        initial = boundary
        for hit_index, hit in enumerate(hits):
            initial = compose_reused_gdn_states(hit["states"][-1:], hit["log_decay"][-1:], initial[0]).to(state.dtype)
            if checkpoint is not None and checkpoint[1:] == ("reuse", hit_index):
                checkpoint_state.copy_(initial)
        if checkpoint is not None and checkpoint[1] == 1 and checkpoint[2] == 0:
            checkpoint_state.copy_(initial)
        _, _, final_state = chunk_gated_delta_rule_fwd_h(
            k[:, left:], w[:, left:], u[:, left:], g[:, left:],
            initial_state=initial, output_final_state=True, state_dtype=state.dtype,
            out=(h[:, left_chunks:], v_new[:, left:]),
            **checkpoint_args(1),
        )
        if checkpoint is not None:
            if checkpoint[1] == 1 and checkpoint[2] == right:
                checkpoint_state.copy_(final_state)
            context.kvb_end_prefix_states.setdefault(checkpoint[0], {})[self.prefix] = (
                checkpoint_conv, checkpoint_state[0],
            )
        result = chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g, scale=k.shape[-1] ** -0.5,
            cu_seqlens=meta.cu_seqlens, chunk_offsets=meta.chunk_offsets_chunk64,
        )
        return result.squeeze(0), final_state[0], conv_work[1]

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        """
        Core attention computation (called by custom op).
        """
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run
            return

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        _log_decode_state_copy_dispatch(self, attn_metadata, forward_context)
        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = getattr(forward_context, "kvb_gdn_work_cache", None) or self.kv_cache
        attn_metadata = prepare_end_prefix_checkpoint(
            self, mixed_qkv, attn_metadata, forward_context, self_kv_cache,
        )
        attn_metadata = prepare_recompute_checkpoints(
            self, attn_metadata, forward_context, self_kv_cache[1], mixed_qkv, self_kv_cache[0],
        )
        conv_state = self_kv_cache[0].transpose(-1, -2)
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            mixed_qkv_spec = causal_conv1d_update_npu(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][: attn_metadata.num_spec_decodes],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        # 1.2: Process the remaining part
        is_all_mode = getattr(attn_metadata, "is_all_mode", False)
        if is_all_mode:
            mixed_qkv_non_spec = _run_all_mode_non_spec_conv1d(
                mixed_qkv_non_spec,
                self_kv_cache[0],
                conv_weights,
                attn_metadata,
                non_spec_state_indices_tensor,
                self.conv1d.bias,
                self.activation,
            )
        elif attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                conv_weights_T = conv_weights.transpose(0, 1)
                activation_num = 1 if self.activation else 0
                (
                    query_start_loc_opt,
                    cache_indices_opt,
                    initial_state_mode_opt,
                ) = get_non_spec_causal_conv1d_host_args(attn_metadata)
                mixed_qkv_non_spec = torch.ops._C_ascend.npu_causal_conv1d_custom(
                    mixed_qkv_non_spec,
                    conv_weights_T,
                    conv_state=self_kv_cache[0],
                    bias_opt=self.conv1d.bias,
                    query_start_loc_opt=query_start_loc_opt,
                    cache_indices_opt=cache_indices_opt,
                    initial_state_mode_opt=initial_state_mode_opt,
                    num_accepted_tokens_opt=[],
                    activation_mode=activation_num,
                    pad_slot_id=PAD_SLOT_ID,
                    run_mode=0,
                )
        elif attn_metadata.num_decodes > 0:
            mixed_qkv_non_spec = causal_conv1d_update_npu(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[: attn_metadata.num_actual_tokens],
                validate_data=True,
            )
        else:
            mixed_qkv_non_spec = None

        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

        # 2. Recurrent attention
        if self.gqa_interleaved_layout:
            # Qwen3Next: torch_npu ops support float16/bf16 ssm_state.
            # g/beta are needed for both spec-decode and decode, so compute unconditionally.
            g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
            if getattr(self, "_save_g_to_kv_cache", False):
                token_indices = getattr(
                    attn_metadata, "_ascend_g_prefill_token_indices", None
                )
                slot_mapping = getattr(
                    attn_metadata, "_ascend_g_prefill_slot_mapping", None
                )
                if (
                    (token_indices is None or slot_mapping is None)
                    and attn_metadata.num_prefills > 0
                ):
                    raise RuntimeError(
                        "Qwen3.5 g KV cache is enabled but prefill slot metadata "
                        "was not built."
                    )
                # Decode-only / graph-capture metadata carries no prefill indices.
                if token_indices is not None and token_indices.numel() > 0:
                    assert slot_mapping is not None
                    self._save_prefill_g(
                        g, token_indices, slot_mapping,
                        beta=beta if getattr(forward_context, "kvb_beta_correction", False) else None,
                    )

            if spec_sequence_masks is not None:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    g_spec = g
                    beta_spec = beta
                    g_non_spec = None
                    beta_non_spec = None
                else:
                    g_spec = g.index_select(1, spec_token_indx)
                    beta_spec = beta.index_select(1, spec_token_indx)
                    g_non_spec = g.index_select(1, non_spec_token_indx)
                    beta_non_spec = beta.index_select(1, non_spec_token_indx)
            else:
                g_spec = None
                beta_spec = None
                g_non_spec = g
                beta_non_spec = beta

            # 2.1: Process the multi-query part
            if spec_sequence_masks is not None:
                cu_seqlens = spec_query_start_loc[: attn_metadata.num_spec_decodes + 1]
                actual_seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                query_spec = l2norm_fwd(query_spec)
                key_spec = l2norm_fwd(key_spec)
                core_attn_out_spec = torch_npu.npu_recurrent_gated_delta_rule(
                    query=query_spec.squeeze(0),
                    key=key_spec.squeeze(0),
                    value=value_spec.squeeze(0),
                    g=g_spec.squeeze(0),
                    beta=beta_spec.squeeze(0),
                    state=ssm_state,
                    scale=key_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=spec_state_indices_tensor.flatten(),
                    num_accepted_tokens=num_accepted_tokens.to(torch.int32),
                ).unsqueeze(0)
            else:
                core_attn_out_spec, last_recurrent_state = None, None

            # 2.2: Process the remaining part
            if is_all_mode:
                core_attn_out_non_spec, last_recurrent_state = _run_all_mode_non_spec_recurrent(
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                    ssm_state,
                    attn_metadata,
                    non_spec_query_start_loc,
                    non_spec_state_indices_tensor,
                    transpose_state=True,
                    use_torch_npu_kernel=True,
                )
            elif attn_metadata.num_prefills > 0:
                initial_state = ssm_state[non_spec_state_indices_tensor].transpose(-1, -2).contiguous()
                clear_ssm_states(initial_state, has_initial_state)
                (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=non_spec_query_start_loc,
                    prebuilt_meta=get_non_spec_chunked_prefill_meta(attn_metadata),
                    head_first=False,
                    use_qk_l2norm_in_kernel=True,
                )
                ssm_state[non_spec_state_indices_tensor] = (
                    last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
                )
            elif attn_metadata.num_decodes > 0:
                cu_seqlens = non_spec_query_start_loc[: attn_metadata.num_decodes + 1]
                actual_seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                query_non_spec = l2norm_fwd(query_non_spec)
                key_non_spec = l2norm_fwd(key_non_spec)
                core_attn_out_non_spec = torch_npu.npu_recurrent_gated_delta_rule(
                    query=query_non_spec.squeeze(0),
                    key=key_non_spec.squeeze(0),
                    value=value_non_spec.squeeze(0),
                    g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
                    beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
                    state=ssm_state,
                    scale=key_non_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=non_spec_state_indices_tensor,
                ).unsqueeze(0)
        else:
            # Qwen3.5: torch_npu ops do not support float32 ssm_state, use FLA ops instead.
            # NOTE: Once torch_npu supports float32 ssm_state, this branch can be removed.
            if attn_metadata.num_prefills > 0 or spec_sequence_masks is not None:
                g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
                if getattr(self, "_save_g_to_kv_cache", False):
                    token_indices = getattr(
                        attn_metadata, "_ascend_g_prefill_token_indices", None
                    )
                    slot_mapping = getattr(
                        attn_metadata, "_ascend_g_prefill_slot_mapping", None
                    )
                    if (
                        (token_indices is None or slot_mapping is None)
                        and attn_metadata.num_prefills > 0
                    ):
                        raise RuntimeError(
                            "Qwen3.5 g KV cache is enabled but prefill slot metadata "
                            "was not built."
                        )
                    # Decode-only / graph-capture metadata carries no prefill indices.
                    if token_indices is not None and token_indices.numel() > 0:
                        assert slot_mapping is not None
                        self._save_prefill_g(
                            g, token_indices, slot_mapping,
                            beta=beta if getattr(forward_context, "kvb_beta_correction", False) else None,
                        )

                if spec_sequence_masks is not None:
                    if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                        g_spec = g
                        beta_spec = beta
                        g_non_spec = None
                        beta_non_spec = None
                    else:
                        g_spec = g.index_select(1, spec_token_indx)
                        beta_spec = beta.index_select(1, spec_token_indx)
                        g_non_spec = g.index_select(1, non_spec_token_indx)
                        beta_non_spec = beta.index_select(1, non_spec_token_indx)
                else:
                    g_spec = None
                    beta_spec = None
                    g_non_spec = g
                    beta_non_spec = beta

                # 2.1: Process the multi-query part
                if spec_sequence_masks is not None:
                    core_attn_out_spec, last_recurrent_state = fused_recurrent_gated_delta_rule(
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        g=g_spec,
                        beta=beta_spec,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[: attn_metadata.num_spec_decodes + 1],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=True,
                    )
                else:
                    core_attn_out_spec, last_recurrent_state = None, None

                # 2.2: Process the remaining part
                if is_all_mode:
                    core_attn_out_non_spec, last_recurrent_state = _run_all_mode_non_spec_recurrent(
                        query_non_spec,
                        key_non_spec,
                        value_non_spec,
                        g_non_spec,
                        beta_non_spec,
                        ssm_state,
                        attn_metadata,
                        non_spec_query_start_loc,
                        non_spec_state_indices_tensor,
                        transpose_state=False,
                        use_torch_npu_kernel=False,
                    )
                elif attn_metadata.num_prefills > 0:
                    initial_state = ssm_state[non_spec_state_indices_tensor].contiguous()
                    clear_ssm_states(initial_state, has_initial_state)
                    (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=initial_state,
                        output_final_state=True,
                        cu_seqlens=non_spec_query_start_loc,
                        prebuilt_meta=get_non_spec_chunked_prefill_meta(attn_metadata),
                        head_first=False,
                        use_qk_l2norm_in_kernel=True,
                    )
                    ssm_state[non_spec_state_indices_tensor] = last_recurrent_state.to(ssm_state.dtype)
                elif attn_metadata.num_decodes > 0:
                    core_attn_out_non_spec, last_recurrent_state = fused_recurrent_gated_delta_rule(
                        q=query_non_spec,
                        k=key_non_spec,
                        v=value_non_spec,
                        g=g_non_spec,
                        beta=beta_non_spec,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=non_spec_query_start_loc[: attn_metadata.num_decodes + 1],
                        ssm_state_indices=non_spec_state_indices_tensor,
                        use_qk_l2norm_in_kernel=True,
                    )
                else:
                    core_attn_out_non_spec, last_recurrent_state = None, None
            elif attn_metadata.num_decodes > 0:
                core_attn_out_spec = None
                # All-mode: pre-copy SOURCE → DEST before in-place kernel
                if is_all_mode and not getattr(attn_metadata, "skip_state_copy", False):
                    src_slots = attn_metadata.block_state_indices
                    dst_slots = non_spec_state_indices_tensor
                    _copy_slots_if_needed(ssm_state, src_slots, dst_slots)
                core_attn_out_non_spec = fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log.contiguous(),
                    dt_bias=self.dt_bias.contiguous(),
                    q=query_non_spec.contiguous(),
                    k=key_non_spec.contiguous(),
                    v=value_non_spec.contiguous(),
                    a=a.contiguous(),
                    b=b.contiguous(),
                    initial_state_source=ssm_state,
                    initial_state_indices=non_spec_state_indices_tensor,
                    cu_seqlens=non_spec_query_start_loc,
                    use_qk_l2norm_in_kernel=True,
                    softplus_beta=1.0,
                    softplus_threshold=20.0,
                )
            else:
                core_attn_out_spec, core_attn_out_non_spec = None, None
        # 3. Merge core attention output
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            _copy_core_attn_output(core_attn_out, merged_out, num_actual_tokens)
        elif spec_sequence_masks is not None:
            _copy_core_attn_output(core_attn_out, core_attn_out_spec, num_actual_tokens)
        else:
            _copy_core_attn_output(core_attn_out, core_attn_out_non_spec, num_actual_tokens)
