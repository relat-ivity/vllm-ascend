# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

from .utils import prepare_chunk_indices, prepare_chunk_offsets, safe_exp

_CONDITIONS = ("seq7168",)


@triton.jit
def apply_kvb_jumps(
    state, clean, decay, first, stop, head, H, K, V, key, value, mask,
    snapshots, jump_output, STORE_CHECKPOINT: tl.constexpr,
):
    for jump in range(first, stop):
        base = clean + (jump * H + head) * K * V
        update = tl.load(base + key * V + value, mask=mask, other=0.0)
        factor = tl.load(decay + jump * H + head)
        state = update + factor * state
        if STORE_CHECKPOINT:
            output = tl.load(jump_output + jump)
            if output >= 0:
                ptr = snapshots + (output * H + head) * K * V + key * V + value
                tl.store(ptr, state, mask=mask)
    return state


@triton.jit
def store_partial_checkpoint(
    output, index, position, last_idx, tile, BT, k, v, state, g_ptr,
    offs_t, mask_t, offs_k, offs_v, mask_kv, K, V,
):
    if tile * BT < position and position <= last_idx + 1:
        checkpoint_g = tl.load(g_ptr + position - 1)
        token_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)
        weights = tl.where(offs_t < position, safe_exp(checkpoint_g - token_g), 0.0)
        residual = (v * weights[:, None]).to(k.dtype)
        snapshot = state * tl.exp(checkpoint_g) + tl.dot(k, residual)
        ptr = output + index * K * V + offs_k * V + offs_v
        tl.store(ptr, snapshot, mask=mask_kv)


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_CHECKPOINT": lambda args: args["checkpoint_states"] is not None,
        "USE_KVB_CHAIN": lambda args: args["chain_tiles"] is not None,
        "STORE_RECOMPUTE_CHECKPOINTS": lambda args: args["recompute_states"] is not None,
        "STORE_CACHE_CHECKPOINTS": lambda args: args["cache_checkpoint_states"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "H", "Hg", "K", "V"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    checkpoint_positions,
    checkpoint_states,
    cache_checkpoint_slots,
    cache_checkpoint_states,
    recompute_tiles,
    recompute_states,
    chain_tiles,
    chain_clean,
    chain_decay,
    chain_outputs,
    chain_snapshots,
    T,
    H,
    Hg,
    K,
    V,
    BT: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_CHECKPOINT: tl.constexpr,
    STORE_CACHE_CHECKPOINTS: tl.constexpr,
    STORE_RECOMPUTE_CHECKPOINTS: tl.constexpr,
    USE_KVB_CHAIN: tl.constexpr,
    RECOMPUTE_WIDTH: tl.constexpr,
    STORE_CHAIN_CHECKPOINTS: tl.constexpr,
    CACHE_STRIDE_SLOT: tl.constexpr,
    CACHE_STRIDE_HEAD: tl.constexpr,
    CACHE_STRIDE_KEY: tl.constexpr,
    CACHE_STRIDE_VALUE: tl.constexpr,
):
    i_nh = tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    T_max = 1 * T
    if USE_KVB_CHAIN:
        NT = tl.load(chain_tiles)
        bos, boh = 0, 0
    elif IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    stride_v = H * V
    stride_k = Hg * K
    stride_w = H * K
    checkpoint_end = -1
    if STORE_CHECKPOINT:
        checkpoint_end = tl.load(checkpoint_positions + i_n)

    b_h1_bv1 = tl.zeros([128, 64], dtype=tl.float32)
    b_h1_bv2 = tl.zeros([128, 64], dtype=tl.float32)
    # create b_hupd_bv1 and b_hupd_bv2

    v_start1 = 0
    v_start2 = 64

    offs_k = tl.arange(0, 128)[:, None]
    offs_v1 = v_start1 + tl.arange(0, 64)[None, :]
    offs_v2 = v_start2 + tl.arange(0, 64)[None, :]
    mask_kv1 = (offs_k < K) & (offs_v1 < V)
    mask_kv2 = (offs_k < K) & (offs_v2 < V)

    # load initial state
    if USE_INITIAL_STATE:
        h0_ptr = h0 + i_nh * K * V
        ptr_h0_bv1 = h0_ptr + offs_k * V + offs_v1 * 1
        b_h1_bv1 += tl.load(ptr_h0_bv1, mask=mask_kv1, other=0.0).to(tl.float32)

        ptr_h0_bv2 = h0_ptr + offs_k * V + offs_v2 * 1
        b_h1_bv2 += tl.load(ptr_h0_bv2, mask=mask_kv2, other=0.0).to(tl.float32)

    # The packed WY/output layout has one row per compute span. A chain
    # program instead follows one request across all of its spans and jumps.
    for tile in range(NT):
        i_t = tile
        if USE_KVB_CHAIN:
            layout = chain_tiles + 1 + 5 * tile
            bos = tl.load(layout)
            T = tl.load(layout + 1)
            i_t = tl.load(layout + 2)
            first_jump = tl.load(layout + 3)
            last_jump = tl.load(layout + 4)
            b_h1_bv1 = apply_kvb_jumps(
                b_h1_bv1, chain_clean, chain_decay, first_jump, last_jump,
                i_h, H, K, V, offs_k, offs_v1, mask_kv1,
                chain_snapshots, chain_outputs, STORE_CHAIN_CHECKPOINTS,
            )
            b_h1_bv2 = apply_kvb_jumps(
                b_h1_bv2, chain_clean, chain_decay, first_jump, last_jump,
                i_h, H, K, V, offs_k, offs_v2, mask_kv2,
                chain_snapshots, chain_outputs, STORE_CHAIN_CHECKPOINTS,
            )
        flat_tile = boh + tile
        h_base = h + flat_tile * H * K * V + i_h * K * V

        p_h1_bv1 = tl.make_block_ptr(h_base, (K, V), (V, 1), (0, v_start1), (128, 64), (1, 0))
        tl.store(p_h1_bv1, b_h1_bv1.to(p_h1_bv1.dtype.element_ty), boundary_check=(0, 1))

        p_h1_bv2 = tl.make_block_ptr(h_base, (K, V), (V, 1), (0, v_start2), (128, 64), (1, 0))
        tl.store(p_h1_bv2, b_h1_bv2.to(p_h1_bv2.dtype.element_ty), boundary_check=(0, 1))

        # h remains in the output kernel's dtype. Reusable block checkpoints
        # bypass that rounded history and come straight from the accumulator.
        if STORE_CACHE_CHECKPOINTS:
            cache_slot = tl.load(cache_checkpoint_slots + boh + i_t)
            if cache_slot >= 0:
                cache_base = cache_checkpoint_states + cache_slot * CACHE_STRIDE_SLOT + i_h * CACHE_STRIDE_HEAD
                ptr1 = cache_base + offs_k * CACHE_STRIDE_KEY + offs_v1 * CACHE_STRIDE_VALUE
                ptr2 = cache_base + offs_k * CACHE_STRIDE_KEY + offs_v2 * CACHE_STRIDE_VALUE
                tl.store(ptr1, b_h1_bv1, mask=mask_kv1)
                tl.store(ptr2, b_h1_bv2, mask=mask_kv2)

        offs_t_wv = (i_t * BT + tl.arange(0, BT))[:, None]
        offs_k_wv = tl.arange(0, 128)[None, :]
        mask_w = (offs_t_wv < T) & (offs_k_wv < K)

        w_base = w + bos * H * K + i_h * K
        ptr_w = w_base + offs_t_wv * stride_w + offs_k_wv * 1
        b_w = tl.load(ptr_w, mask=mask_w, other=0.0)

        k_base = k + bos * Hg * K + (i_h // (H // Hg)) * K
        p_k = tl.make_block_ptr(k_base, (K, T), (1, stride_k), (0, i_t * BT), (128, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))

        v_new_base = v_new + bos * H * V + i_h * V

        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + bos + i_h * T_max + last_idx)

        offs_t = i_t * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        g_ptr = g + bos + i_h * T_max
        b_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)

        b_g = safe_exp(b_g_last - b_g)
        b_g_last = tl.exp(b_g_last)

        offs_t_v = (i_t * BT + tl.arange(0, BT))[:, None]
        mask_v1 = (offs_t_v < T) & (offs_v1 < V)

        v_base = v + bos * H * V + i_h * V
        ptr_v1 = v_base + offs_t_v * stride_v + offs_v1 * 1
        b_v1 = tl.load(ptr_v1, mask=mask_v1, other=0.0)
        b_v_new1 = b_v1.to(tl.float32)
        b_v_new1 -= tl.dot(b_w, b_h1_bv1.to(b_w.dtype))

        # Capture a partial chunk from the SAME WY residual and entry state.
        # Never split/restart WY or alter the live recurrent accumulator.
        if STORE_CHECKPOINT:
            if i_t * BT < checkpoint_end and checkpoint_end < last_idx + 1:
                checkpoint_g = tl.load(g_ptr + checkpoint_end - 1)
                token_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)
                weights = tl.where(offs_t < checkpoint_end, safe_exp(checkpoint_g - token_g), 0.0)
                partial_v = (b_v_new1 * weights[:, None]).to(k.dtype.element_ty)
                snapshot = b_h1_bv1 * tl.exp(checkpoint_g) + tl.dot(b_k, partial_v)
                ptr = checkpoint_states + i_nh * K * V + offs_k * V + offs_v1
                tl.store(ptr, snapshot, mask=mask_kv1)

        if STORE_RECOMPUTE_CHECKPOINTS:
            for point in tl.static_range(RECOMPUTE_WIDTH):
                entry = recompute_tiles + 2 * (flat_tile * RECOMPUTE_WIDTH + point)
                recompute_position = tl.load(entry)
                recompute_index = tl.load(entry + 1)
                store_partial_checkpoint(
                    recompute_states, recompute_index * H + i_h, recompute_position,
                    last_idx, i_t, BT, b_k, b_v_new1, b_h1_bv1, g_ptr,
                    offs_t, mask_t, offs_k, offs_v1, mask_kv1, K, V,
                )

        if SAVE_NEW_VALUE:
            p_v_new1 = tl.make_block_ptr(v_new_base, (T, V), (stride_v, 1), (i_t * BT, v_start1), (BT, 64), (1, 0))
            tl.store(p_v_new1, b_v_new1.to(p_v_new1.dtype.element_ty), boundary_check=(0, 1))

        if USE_G:
            b_v_new1 = b_v_new1 * b_g[:, None]
            b_h1_bv1 = b_h1_bv1 * b_g_last

        b_v_new1 = b_v_new1.to(k.dtype.element_ty)
        b_h1_bv1 += tl.dot(b_k, b_v_new1)
        if STORE_CHECKPOINT:
            if checkpoint_end == last_idx + 1:
                ptr = checkpoint_states + i_nh * K * V + offs_k * V + offs_v1
                tl.store(ptr, b_h1_bv1, mask=mask_kv1)

        mask_v2 = (offs_t_v < T) & (offs_v2 < V)
        ptr_v2 = v_base + offs_t_v * stride_v + offs_v2 * 1
        b_v2 = tl.load(ptr_v2, mask=mask_v2, other=0.0)
        b_v_new2 = b_v2.to(tl.float32)
        b_v_new2 -= tl.dot(b_w, b_h1_bv2.to(b_w.dtype))
        if STORE_CHECKPOINT:
            if i_t * BT < checkpoint_end and checkpoint_end < last_idx + 1:
                checkpoint_g = tl.load(g_ptr + checkpoint_end - 1)
                token_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)
                weights = tl.where(offs_t < checkpoint_end, safe_exp(checkpoint_g - token_g), 0.0)
                partial_v = (b_v_new2 * weights[:, None]).to(k.dtype.element_ty)
                snapshot = b_h1_bv2 * tl.exp(checkpoint_g) + tl.dot(b_k, partial_v)
                ptr = checkpoint_states + i_nh * K * V + offs_k * V + offs_v2
                tl.store(ptr, snapshot, mask=mask_kv2)

        if STORE_RECOMPUTE_CHECKPOINTS:
            for point in tl.static_range(RECOMPUTE_WIDTH):
                entry = recompute_tiles + 2 * (flat_tile * RECOMPUTE_WIDTH + point)
                recompute_position = tl.load(entry)
                recompute_index = tl.load(entry + 1)
                store_partial_checkpoint(
                    recompute_states, recompute_index * H + i_h, recompute_position,
                    last_idx, i_t, BT, b_k, b_v_new2, b_h1_bv2, g_ptr,
                    offs_t, mask_t, offs_k, offs_v2, mask_kv2, K, V,
                )

        if SAVE_NEW_VALUE:
            p_v_new2 = tl.make_block_ptr(v_new_base, (T, V), (stride_v, 1), (i_t * BT, v_start2), (BT, 64), (1, 0))
            tl.store(p_v_new2, b_v_new2.to(p_v_new2.dtype.element_ty), boundary_check=(0, 1))

        if USE_G:
            b_v_new2 = b_v_new2 * b_g[:, None]
            b_h1_bv2 = b_h1_bv2 * b_g_last

        b_v_new2 = b_v_new2.to(k.dtype.element_ty)
        b_h1_bv2 += tl.dot(b_k, b_v_new2)
        if STORE_CHECKPOINT:
            if checkpoint_end == last_idx + 1:
                ptr = checkpoint_states + i_nh * K * V + offs_k * V + offs_v2
                tl.store(ptr, b_h1_bv2, mask=mask_kv2)

    if USE_KVB_CHAIN:
        tail = chain_tiles + 1 + 5 * NT
        first_jump = tl.load(tail)
        last_jump = tl.load(tail + 1)
        b_h1_bv1 = apply_kvb_jumps(
            b_h1_bv1, chain_clean, chain_decay, first_jump, last_jump,
            i_h, H, K, V, offs_k, offs_v1, mask_kv1,
            chain_snapshots, chain_outputs, STORE_CHAIN_CHECKPOINTS,
        )
        b_h1_bv2 = apply_kvb_jumps(
            b_h1_bv2, chain_clean, chain_decay, first_jump, last_jump,
            i_h, H, K, V, offs_k, offs_v2, mask_kv2,
            chain_snapshots, chain_outputs, STORE_CHAIN_CHECKPOINTS,
        )

    # epilogue
    if STORE_FINAL_STATE:
        ht_ptr = ht + i_nh * K * V

        p_ht1_bv1 = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (0, v_start1), (128, 64), (1, 0))
        tl.store(p_ht1_bv1, b_h1_bv1.to(p_ht1_bv1.dtype.element_ty), boundary_check=(0, 1))

        p_ht1_bv2 = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (0, v_start2), (128, 64), (1, 0))
        tl.store(p_ht1_bv2, b_h1_bv2.to(p_ht1_bv2.dtype.element_ty), boundary_check=(0, 1))


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,  # SY: remove this argument and force chunk size 64?
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    state_dtype: torch.dtype | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_states: torch.Tensor | None = None,
    cache_checkpoint_slots: torch.Tensor | None = None,
    cache_checkpoint_states: torch.Tensor | None = None,
    recompute_checkpoints: tuple[torch.Tensor, torch.Tensor] | None = None,
    chain: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run unchanged recurrent chunks with an optional state side output.

    checkpoint_positions contains one local, END-inclusive token count per
    sequence; nonpositive entries disable capture for that sequence. Caller
    owns checkpoint_states [N, H, K, V]. The normal return tuple is unchanged.
    Optional cache_checkpoint_slots maps flattened chunk indices to physical
    slots (-1 disables a write); cache_checkpoint_states is a possibly strided
    [slots, H, K, V] view of the FP32 pool. It is written before each chunk.
    """
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            chunk_offsets,
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    if (checkpoint_positions is None) != (checkpoint_states is None):
        raise ValueError("checkpoint positions and output must be provided together")
    if checkpoint_states is not None:
        if checkpoint_positions.shape != (N,) or checkpoint_states.shape != (N, H, K, V):
            raise ValueError("invalid GDN checkpoint shape")
        if checkpoint_positions.device != k.device or checkpoint_states.device != k.device:
            raise ValueError("GDN checkpoint buffers must be on the input device")
        if checkpoint_positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("GDN checkpoint positions must be integer token counts")
        if not checkpoint_positions.is_contiguous() or not checkpoint_states.is_contiguous():
            raise ValueError("GDN checkpoint buffers must be contiguous")
    cache_strides = (0, 0, 0, 0)
    if (cache_checkpoint_slots is None) != (cache_checkpoint_states is None):
        raise ValueError("cache checkpoint slots and state pool must be provided together")
    if cache_checkpoint_states is not None:
        if cache_checkpoint_slots.shape != (B * NT,) or cache_checkpoint_states.shape[1:] != (H, K, V):
            raise ValueError("invalid GDN cache checkpoint shape")
        if cache_checkpoint_states.ndim != 4 or cache_checkpoint_states.dtype != torch.float32:
            raise ValueError("GDN reusable checkpoints require an FP32 state pool")
        if cache_checkpoint_slots.device != k.device or cache_checkpoint_states.device != k.device:
            raise ValueError("GDN cache checkpoint buffers must be on the input device")
        if cache_checkpoint_slots.dtype not in (torch.int32, torch.int64) or not cache_checkpoint_slots.is_contiguous():
            raise ValueError("GDN cache checkpoint slots must be contiguous integers")
        cache_strides = cache_checkpoint_states.stride()

    # h must use k.dtype (bf16) to match q in chunk_fwd_kernel_o's tl.dot.
    # state_dtype only controls final_state (for pool compatibility).
    if out is None:
        h = k.new_empty(B, NT, H, K, V, dtype=k.dtype)
        v_new = torch.empty_like(u) if save_new_value else None
    else:
        h, v_new = out
    recompute_tiles, recompute_states = recompute_checkpoints or (None, None)
    chain_tiles, chain_clean, chain_decay, chain_outputs, chain_snapshots = chain or (None, None, None, None, None)
    if chain is not None:
        N = 1
    final_state = (
        k.new_empty(N, H, K, V, dtype=state_dtype if state_dtype is not None else torch.float32)
        if output_final_state
        else None
    )

    g = g.transpose(1, 2).contiguous()

    def grid(meta):
        return (1, N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        chain_tiles=chain_tiles,
        chain_clean=chain_clean,
        chain_decay=chain_decay,
        chain_outputs=chain_outputs,
        chain_snapshots=chain_snapshots,
        recompute_tiles=recompute_tiles,
        recompute_states=recompute_states,
        checkpoint_positions=checkpoint_positions,
        checkpoint_states=checkpoint_states,
        cache_checkpoint_slots=cache_checkpoint_slots,
        cache_checkpoint_states=cache_checkpoint_states,
        STORE_CHAIN_CHECKPOINTS=chain_outputs is not None,
        RECOMPUTE_WIDTH=0 if recompute_tiles is None else recompute_tiles.shape[1] // 2,
        CACHE_STRIDE_SLOT=cache_strides[0],
        CACHE_STRIDE_HEAD=cache_strides[1],
        CACHE_STRIDE_KEY=cache_strides[2],
        CACHE_STRIDE_VALUE=cache_strides[3],
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_warps=4,
        num_stages=2,
    )
    return h, v_new, final_state
