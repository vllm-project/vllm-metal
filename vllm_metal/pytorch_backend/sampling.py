# SPDX-License-Identifier: Apache-2.0
"""MPS implementations of MRv2 sampling kernels; policy stays in vLLM."""

# vLLM v0.34.0 sampler policy:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/sampler.py#L223-L357
# Kernel launch keywords retain the upstream Triton signatures.
# Temperature ABI: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/gumbel.py
# Min-p ABI: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/min_p.py
# Gumbel wrapper, rebound because its block combine needs Triton: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/gumbel.py#L393-L489
# Top-k / top-p wrapper, rebound so MPS avoids full-vocab torch.sort:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/sample/ops/topk_topp_sampler.py#L198-L219
# Logit-bias wrapper, rebound because its launcher calls triton.next_power_of_2:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/logit_bias.py#L303-L349
# Penalties wrappers, rebound because upstream uses Triton bincount/penalty kernels:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/penalties.py#L186-L295
# Thinking-budget wrapper, rebound because upstream uses Triton marker-scan kernels:
# https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/thinking_budget.py
# ruff: noqa: N803

from functools import cache

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_metal import envs
from vllm_metal.metal.build import prepare_metallib

# Upstream's vocabulary block; the shader reduces one block per threadgroup.
_BLOCK_SIZE = 1024
# Shared threadgroup width matching sampling_filter.metal.
_FILTER_THREADGROUP_SIZE = 512


@cache
def _sampling_library():
    path = prepare_metallib(
        "sampling_kern", build_from_source=envs.VLLM_METAL_BUILD_FROM_SOURCE
    )
    return torch.mps.load_metallib(path)


@cache
def _sampling_filter_kernel():
    library = _sampling_library()
    unused_k = torch.empty(1, dtype=torch.int32, device="mps")
    unused_p = torch.empty(1, dtype=torch.float32, device="mps")
    return library, library.mps_sampling_filter, unused_k, unused_p


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Apply per-row top-k and/or top-p masking in place via the shared Metal shader."""
    del has_topp_only_rows
    if k is None and p is None:
        return logits
    if logits.device.type != "mps":
        return apply_top_k_top_p_pytorch(
            logits, k, p, allow_cpu_sync=logits.device.type == "cpu"
        )
    if logits.ndim != 2:
        raise ValueError(
            f"apply_top_k_top_p expects 2D [batch, vocab] logits, got {logits.shape}"
        )

    batch_size, vocab_size = logits.shape
    if batch_size == 0 or vocab_size == 0:
        return logits
    if logits.dtype != torch.float32:
        logits = logits.float()
    if logits.stride(1) != 1 or logits.stride(0) < vocab_size:
        # Each threadgroup must own a distinct, contiguous vocabulary row.
        logits = logits.contiguous()

    _, kernel, unused_k, unused_p = _sampling_filter_kernel()
    if k is not None:
        if k.ndim != 1 or k.shape[0] != batch_size:
            raise ValueError(
                f"apply_top_k_top_p expects 1D k of length {batch_size}, got {k.shape}"
            )
        k_buf = k.to(device=logits.device, dtype=torch.int32).contiguous()
    else:
        k_buf = unused_k

    if p is not None:
        if p.ndim != 1 or p.shape[0] != batch_size:
            raise ValueError(
                f"apply_top_k_top_p expects 1D p of length {batch_size}, got {p.shape}"
            )
        p_buf = p.to(device=logits.device, dtype=torch.float32).contiguous()
    else:
        p_buf = unused_p

    kernel(
        logits,
        k_buf,
        p_buf,
        vocab_size,
        logits.stride(0),
        int(k is not None),
        int(p is not None),
        threads=(batch_size * _FILTER_THREADGROUP_SIZE, 1, 1),
        group_size=(_FILTER_THREADGROUP_SIZE, 1, 1),
    )
    return logits


# Upstream's logprob kernel streams each row. The MPS scorer materializes fp32
# rows, so it works in chunks of at most this many elements (32 MiB as fp32).
_MAX_LOGPROB_CHUNK_ELEMENTS = 1 << 23


@cache
def _gumbel_kernel():
    library = _sampling_library()
    # The shared shader accepts an optional candidate-to-vocabulary map.
    unused_ids = torch.empty(1, dtype=torch.int32, device="mps")
    return library, library.gumbel_sample, unused_ids


def temperature(logits, stride, mapping, values, vocab_size, BLOCK_SIZE):
    temp = values[mapping.long(), None]
    logits.div_(torch.where(temp == 0, 1, temp))


def min_p(logits, stride, mapping, values, vocab_size, BLOCK_SIZE):
    threshold = logits.amax(-1, keepdim=True) + values[mapping.long(), None].log()
    logits.masked_fill_(logits < threshold, -float("inf"))


def apply_logit_bias(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    pos: torch.Tensor,
    num_allowed_token_ids: torch.Tensor,
    allowed_token_ids: torch.Tensor,
    num_logit_bias: torch.Tensor,
    logit_bias_token_ids: torch.Tensor,
    logit_bias: torch.Tensor,
    min_lens: torch.Tensor,
    num_stop_token_ids: torch.Tensor,
    restore_when_all_masked: torch.Tensor,
    stop_token_ids: torch.Tensor,
    check_all_masked_rows: bool = False,
) -> None:
    """Apply allowed_token_ids, logit_bias, and min_tokens in place on MPS."""
    neg = -float("inf")
    req = expanded_idx_mapping.long()

    def pad_ids(buf: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        # Pad inactive lanes with each row's first valid ID (or 0 when empty)
        # so duplicate scatter targets write the same value with no host sync.
        ids = buf[req].long()
        mask = torch.arange(ids.shape[1], device=logits.device) < counts[:, None]
        first = torch.where(counts[:, None] > 0, ids[:, :1], 0)
        return torch.where(mask, ids, first)

    n_allowed = num_allowed_token_ids[req]
    ids = pad_ids(allowed_token_ids, n_allowed)
    saved = logits.gather(1, ids)
    logits.masked_fill_((n_allowed > 0)[:, None], neg)
    logits.scatter_(1, ids, saved)

    bias_ids = logit_bias_token_ids[req].long()
    mask = (
        torch.arange(bias_ids.shape[1], device=logits.device)
        < num_logit_bias[req, None]
    )
    bias = torch.where(mask, logit_bias[req].to(logits.dtype), 0.0)
    logits.scatter_add_(1, torch.where(mask, bias_ids, 0), bias)

    n_stop = torch.where((pos + 1) < min_lens[req], num_stop_token_ids[req], 0)
    ids = pad_ids(stop_token_ids, n_stop)
    active = (n_stop > 0)[:, None]
    saved = logits.gather(1, ids)
    masked = torch.where(active, neg, saved)
    logits.scatter_(1, ids, masked)
    if check_all_masked_rows:
        restore = (
            (restore_when_all_masked[req] != 0)[:, None]
            & active
            & (logits.amax(dim=-1, keepdim=True) == neg)
        )
        restored = torch.where(saved.isfinite(), saved, neg)
        logits.scatter_(1, ids, torch.where(restore, restored, masked))


@cache
def _bit_masks(device: torch.device) -> torch.Tensor:
    return (1 << torch.arange(32, dtype=torch.int64, device=device)).to(torch.int32)


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    """Populate packed prompt bitmasks and output token counts on MPS."""
    device = prompt_bin_mask.device
    slots = expanded_idx_mapping.long()
    num_words = prompt_bin_mask.shape[1]
    vocab_size = output_bin_counts.shape[1]
    ids = all_token_ids[slots, :max_prefill_len].long()
    pos = torch.arange(max_prefill_len, device=device)[None, :]
    p_len = prompt_len[slots, None]
    in_prompt = pos < p_len
    in_output = (pos >= p_len) & (pos < prefill_len[slots, None])

    prompt_counts = torch.zeros(
        (slots.shape[0], num_words * 32), dtype=torch.int32, device=device
    )
    prompt_counts.scatter_add_(
        1, torch.where(in_prompt, ids, 0), in_prompt.to(torch.int32)
    )
    packed = (
        ((prompt_counts > 0).view(slots.shape[0], num_words, 32) * _bit_masks(device))
        .sum(-1)
        .to(torch.int32)
    )
    prompt_bin_mask.index_copy_(0, slots, packed)

    output_counts = torch.zeros(
        (slots.shape[0], vocab_size), dtype=output_bin_counts.dtype, device=device
    )
    output_counts.scatter_add_(
        1, torch.where(in_output, ids, 0), in_output.to(output_bin_counts.dtype)
    )
    output_bin_counts.index_copy_(0, slots, output_counts)


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor | None,
    expanded_local_pos: torch.Tensor | None,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    """Apply repetition, frequency, and presence penalties in place on MPS."""
    num_tokens, vocab_size = logits.shape
    slots = expanded_idx_mapping.long()
    rep = repetition_penalty[slots, None]
    freq = frequency_penalty[slots, None]
    pres = presence_penalty[slots, None]

    output_counts = output_bin_counts[slots]
    if expanded_local_pos is not None and token_ids is not None and num_tokens > 1:
        # Count earlier draft tokens in speculative verification windows with no host sync.
        idx = torch.arange(num_tokens, device=logits.device)
        start = idx - expanded_local_pos.long()
        in_window = (idx[None, :] > start[:, None]) & (idx[None, :] <= idx[:, None])
        draft_tokens = token_ids[:num_tokens].long()
        valid = in_window & (draft_tokens >= 0) & (draft_tokens < vocab_size)
        prev_tokens = torch.where(valid, draft_tokens, 0)
        output_counts.scatter_add_(1, prev_tokens, valid.to(output_counts.dtype))

    row_logits = logits.float() if logits.dtype != torch.float32 else logits
    seen_output = output_counts > 0
    seen_prompt = (
        prompt_bin_mask[slots, :, None].bitwise_and(_bit_masks(logits.device)) != 0
    ).reshape(num_tokens, -1)[:, :vocab_size]
    factor = torch.where(row_logits > 0, 1.0 / rep, rep)
    row_logits.mul_(torch.where(seen_prompt | seen_output, factor, 1.0))
    row_logits.sub_(freq * output_counts)
    row_logits.sub_(pres * seen_output)
    if row_logits is not logits:
        logits.copy_(row_logits.to(logits.dtype))


def compute_token_logprobs(logits, token_ids):
    # Replaces the launcher, not _topk_log_softmax_kernel: it sizes its gather
    # block with triton.next_power_of_2, which the Triton placeholder lacks.
    token_ids = token_ids.long()
    scores = logits.new_empty(token_ids.shape, dtype=torch.float32)
    rows_per_chunk = max(1, _MAX_LOGPROB_CHUNK_ELEMENTS // logits.shape[-1])
    for row_start in range(0, logits.shape[0], rows_per_chunk):
        row_end = row_start + rows_per_chunk
        # Left unnamed, each chunk's fp32 rows are freed before the next.
        scores[row_start:row_end] = (
            logits[row_start:row_end]
            .log_softmax(-1, dtype=torch.float32)
            .gather(-1, token_ids[row_start:row_end])
        )
    return scores


def ranks(output, logits, logits_stride, token_ids, vocab_size, BLOCK_SIZE):
    selected = logits.gather(-1, token_ids.long()[:, None])
    torch.sum(logits[:, :vocab_size] >= selected, -1, out=output)


def gumbel_sample(
    logits,
    expanded_idx_mapping,
    temperature,
    seed,
    pos,
    apply_temperature,
    is_drafting,
    use_fp64=False,
):
    if use_fp64:
        raise NotImplementedError("MPS does not support FP64 sampling")
    num_tokens, vocab_size = logits.shape
    num_blocks = cdiv(vocab_size, _BLOCK_SIZE)
    local_argmax = logits.new_empty(num_tokens, num_blocks, dtype=torch.int64)
    local_max = logits.new_empty(num_tokens, num_blocks, dtype=torch.float32)
    # Cast a broadcast source row once, even when there are many draws.
    if logits.stride(0) == 0:
        logits = logits[:1].float().expand_as(logits)
    else:
        logits = logits.float()
    _, kernel, unused_ids = _gumbel_kernel()
    kernel(
        logits,
        expanded_idx_mapping.long().contiguous(),
        seed,
        pos.long().contiguous(),
        temperature,
        local_argmax,
        local_max,
        (vocab_size, *logits.stride()),
        _BLOCK_SIZE,
        num_blocks,
        int(apply_temperature),
        unused_ids,
        0,
        threads=(256 * num_blocks, num_tokens, 1),
        group_size=(256, 1, 1),
    )
    # The first maximal block wins, so ties keep the lowest token ID as upstream.
    return local_argmax.gather(1, local_max.argmax(1, keepdim=True)).view(-1)


def apply_grammar_bitmask(
    logits,
    logits_stride,
    logits_indices,
    cu_num_logits,
    bitmask,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE,
    BLOCK_SIZE=None,
):
    """Set the tokens each request's grammar forbids to -inf, in place."""
    indices = logits_indices.long()
    req = indices // MASK_STRIDE
    position = indices % MASK_STRIDE
    start = cu_num_logits[req].long()
    active = position < cu_num_logits[req + 1] - start
    # Positions past a request's logits all write to a spare row, dropped below.
    rows = torch.where(active, start + position, logits.shape[0])
    allowed = bitmask[:, :, None].bitwise_and(_bit_masks(logits.device)) != 0
    forbidden = ~allowed.flatten(1)[:, :vocab_size]
    mask = torch.zeros(
        (logits.shape[0] + 1, vocab_size), dtype=torch.bool, device=logits.device
    )
    mask.index_copy_(0, rows, forbidden)
    logits.masked_fill_(mask[:-1], -float("inf"))


# Upstream's cold-scan block width; bounds temporary scan memory on long prompts.
_THINKING_SCAN_BLOCK = 1024


def _last_marker_match(
    window: torch.Tensor,
    base: torch.Tensor,
    end_pos: torch.Tensor,
    active: torch.Tensor,
    marker: torch.Tensor,
    current: torch.Tensor,
) -> torch.Tensor:
    marker_len = marker.shape[0]
    if window.shape[1] < marker_len:
        return current
    pos = base[:, None].to(current.dtype) + torch.arange(
        window.shape[1] - marker_len + 1, device=window.device, dtype=current.dtype
    )
    matched = (
        active[:, None]
        & (pos + marker_len <= end_pos[:, None])
        & (window.unfold(1, marker_len, 1) == marker).all(dim=-1)
    )
    best = torch.where(matched, pos, -1).amax(dim=1)
    return torch.maximum(current, best)


def _load_effective_tokens(
    all_token_ids: torch.Tensor,
    input_ids: torch.Tensor,
    reqs: torch.Tensor,
    tlen: torch.Tensor,
    first_pos: torch.Tensor,
    pos: torch.Tensor,
) -> torch.Tensor:
    in_idx = (first_pos[:, None] + pos - tlen[:, None] + 1).clamp(
        0, input_ids.shape[0] - 1
    )
    draft = input_ids[in_idx]
    if all_token_ids.shape[1] == 0:
        return draft
    committed = all_token_ids[reqs[:, None], pos.clamp(0, all_token_ids.shape[1] - 1)]
    return torch.where(pos < tlen[:, None], committed, draft)


def apply_thinking_budget(
    logits: torch.Tensor,
    req_ids: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    thinking_token_budget: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    cached_last_start: torch.Tensor,
    cached_last_end: torch.Tensor,
    cached_scan_pos: torch.Tensor,
    reasoning_start_token_ids: torch.Tensor,
    natural_reasoning_end_token_ids: torch.Tensor,
    reasoning_end_token_ids: torch.Tensor,
) -> None:
    """Apply per-request thinking_token_budget in place on MPS."""
    num_tokens, vocab_size = logits.shape
    start_len = reasoning_start_token_ids.shape[0]
    natural_end_len = natural_reasoning_end_token_ids.shape[0]
    end_len = reasoning_end_token_ids.shape[0]
    if (
        num_tokens == 0
        or vocab_size == 0
        or req_ids.numel() == 0
        or not (start_len and natural_end_len and end_len)
    ):
        return

    device = logits.device
    overlap = max(start_len, natural_end_len) - 1

    reqs = req_ids.long()
    safe_reqs = reqs.clamp_min(0)
    active_req = (reqs >= 0) & (thinking_token_budget[safe_reqs] >= 0)
    tlen = total_len[safe_reqs]
    spos = cached_scan_pos[safe_reqs]
    lstart = cached_last_start[safe_reqs]
    lend = cached_last_end[safe_reqs]
    reset = spos > tlen
    spos = torch.where(reset, 0, spos).clamp_min(0)
    lstart = torch.where(reset, -1, lstart)
    lend = torch.where(reset, -1, lend)

    row_reqs = expanded_idx_mapping.long()
    safe_row_reqs = row_reqs.clamp_min(0)
    row_budget = thinking_token_budget[safe_row_reqs]
    active_row = (row_reqs >= 0) & (row_budget >= 0)
    row_local = expanded_local_pos.long()

    # Read both loop bounds in one scalar sync so decode scans only newly
    # committed tokens instead of the full max_model_len row.
    req_span = torch.where(active_req, (tlen - spos).clamp_min(0), 0)
    max_span, max_local = torch.stack(
        (req_span.max().long(), torch.where(active_row, row_local, 0).max())
    ).tolist()

    # Phase 1: incrementally update cached committed-token marker positions.
    max_col = all_token_ids.shape[1] - 1
    for chunk_off in range(0, max_span, _THINKING_SCAN_BLOCK):
        rem = max_span - chunk_off
        win_w = min(_THINKING_SCAN_BLOCK + overlap, rem)
        base = spos.long() + chunk_off
        cols = (base[:, None] + torch.arange(win_w, device=device)).clamp(0, max_col)
        window = all_token_ids[safe_reqs[:, None], cols]
        lstart = _last_marker_match(
            window, base, tlen, active_req, reasoning_start_token_ids, lstart
        )
        lend = _last_marker_match(
            window, base, tlen, active_req, natural_reasoning_end_token_ids, lend
        )

    new_scan_pos = (tlen - overlap).clamp_min(0).to(cached_scan_pos.dtype)
    # Inactive or negative slots write to a spare tail slot so they never
    # collide with slot 0.
    dst = torch.where(active_req, safe_reqs, cached_last_start.shape[0])
    for buf, vals in (
        (cached_last_start, lstart),
        (cached_last_end, lend),
        (cached_scan_pos, new_scan_pos),
    ):
        tmp = torch.cat((buf, buf.new_zeros(1)))
        tmp.index_copy_(0, dst, vals)
        buf.copy_(tmp[:-1])

    # Phase 2: scan uncommitted draft tokens (if any) and force the end marker.
    row_tlen = total_len[safe_row_reqs].long()
    eff_len = row_tlen + row_local
    first_pos = torch.arange(num_tokens, device=device) - row_local
    row_last_start = cached_last_start[safe_row_reqs]
    row_last_end = cached_last_end[safe_row_reqs]

    if max_local > 0:

        def _scan_draft(marker: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
            mlen = marker.shape[0]
            lo = (row_tlen - mlen + 1).clamp_min(0)
            pos = lo[:, None] + torch.arange(max_local + mlen - 1, device=device)
            window = _load_effective_tokens(
                all_token_ids, input_ids, safe_row_reqs, row_tlen, first_pos, pos
            )
            return _last_marker_match(window, lo, eff_len, active_row, marker, current)

        row_last_start = _scan_draft(reasoning_start_token_ids, row_last_start)
        row_last_end = _scan_draft(natural_reasoning_end_token_ids, row_last_end)

    should_force = (
        active_row
        & (row_last_start >= 0)
        & (row_last_start > row_last_end)
        & ((eff_len - (row_last_start.long() + start_len)) >= row_budget.long())
    )

    end_prefix_len = torch.zeros(num_tokens, dtype=torch.long, device=device)
    if end_len > 1:
        tail_w = end_len - 1
        tail_pos = eff_len[:, None] - tail_w + torch.arange(tail_w, device=device)
        tail = _load_effective_tokens(
            all_token_ids, input_ids, safe_row_reqs, row_tlen, first_pos, tail_pos
        )
        for prefix_len in range(1, end_len):
            match = (eff_len >= prefix_len) & (
                tail[:, tail_w - prefix_len :] == reasoning_end_token_ids[:prefix_len]
            ).all(dim=1)
            end_prefix_len = torch.where(match, prefix_len, end_prefix_len)

    force_token_id = reasoning_end_token_ids[end_prefix_len].long()
    rows = torch.arange(num_tokens, device=device)
    col = torch.where(should_force, force_token_id, 0)
    cur = logits[rows, col]
    logits[rows, col] = torch.where(should_force, logits.new_full((), 1.0e9), cur)
