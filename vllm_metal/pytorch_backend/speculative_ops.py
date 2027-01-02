# SPDX-License-Identifier: Apache-2.0
"""MPS tensor operations for upstream MRv2's greedy EAGLE3 and n-gram paths.

The model, auxiliary-state extraction, proposal loop, verifier bookkeeping and
cache management remain upstream. These replace its Triton-only device helpers.
"""

import torch

from vllm_metal.pytorch_backend.input_ops import token_rows


def prepare_prefill_inputs(
    last_indices, step, buffers, batch, sampled, rejected, last, lookahead, max_num_reqs
):
    n, total = batch.num_reqs, batch.num_tokens
    cu = batch.query_start_loc
    offsets, rows = token_rows(cu, total)
    slots = batch.idx_mapping.long()
    ends = cu[1:] - rejected - 1
    next_token = torch.where(sampled > 0, last[slots, 0], lookahead[0, slots])
    shifted = batch.input_ids[(offsets + 1).clamp_max(total - 1)]
    buffers.input_ids[:total] = torch.where(
        offsets == ends[rows], next_token[rows], shifted
    )
    buffers.positions[:total].copy_(batch.positions[:total])
    buffers.query_start_loc[: n + 1].copy_(cu)
    buffers.query_start_loc[n + 1 :].fill_(total)
    buffers.seq_lens[:n].copy_(batch.seq_lens[:n])
    buffers.seq_lens[n:].zero_()
    last_indices[:n].copy_(ends)
    last_indices[n:].zero_()
    step.zero_()
    return last_indices


def prepare_decode_inputs(
    tokens,
    tokens_stride,
    target_lens,
    rejected,
    input_ids,
    positions,
    sample_positions,
    query_start_loc,
    seq_lens,
    max_model_len,
    max_num_reqs,
    BLOCK_SIZE,  # noqa: N803 - upstream kernel launch keyword
    ADVANCE_DRAFT_POSITIONS,  # noqa: N803 - upstream kernel launch keyword
):
    n = tokens.numel()
    input_ids[:n].copy_(tokens)
    sample_positions[:n].add_(1)
    lengths = target_lens[:n] - rejected
    if ADVANCE_DRAFT_POSITIONS:
        positions[:n].add_(1).clamp_max_(max_model_len - 1)
        lengths = (lengths + 1).clamp_max(max_model_len)
    seq_lens[:n].copy_(lengths)
    seq_lens[n:].zero_()
    query_start_loc.copy_(
        torch.arange(
            max_num_reqs + 1, device=tokens.device, dtype=torch.int32
        ).clamp_max(n)
    )


def update_draft_inputs(
    tokens,
    step,
    hidden,
    output,
    next_hidden,
    buffers,
    sample_positions,
    n,
    max_model_len,
    num_steps,
    advance_draft_positions=True,
):
    output[:n].scatter_(1, step.expand(n, 1), tokens[:, None])
    more = step < num_steps - 1
    buffers.input_ids[:n] = torch.where(more, tokens, buffers.input_ids[:n])
    next_hidden[:n] = torch.where(more, hidden[:n], next_hidden[:n])
    sample_positions[:n].add_(more.to(sample_positions.dtype))
    if advance_draft_positions:
        buffers.positions[:n].add_(more).clamp_max_(max_model_len - 1)
        buffers.seq_lens[:n].add_(more).clamp_max_(max_model_len)


def rejection_sample(
    logits,
    draft_logits,
    draft_tokens,
    cu,
    pos,
    mapping,
    expanded_mapping,
    local_pos,
    temperature,
    seed,
    num_steps,
    synthetic_conditional_rates=None,
    **kwargs,
):
    # Greedy verification accepts only the consecutive matching draft prefix,
    # then emits the target's correction (or its bonus token if all matched).
    cols = torch.arange(num_steps + 1, device=logits.device)
    rows = (cu[:-1, None] + cols).long().clamp_max(logits.shape[0] - 1)
    target = logits.argmax(-1)[rows]
    proposed = draft_tokens[(rows[:, :-1] + 1).clamp_max(logits.shape[0] - 1)]
    matches = (target[:, :-1] == proposed) & (cols[:-1] < cu.diff()[:, None] - 1)
    count = matches.to(torch.int32).cumprod(1).sum(1).to(torch.int32) + 1
    return torch.where(cols < count[:, None], target, -1), count


def gather_draft_sampled(
    output_tokens,
    output_positions,
    input_ids,
    positions,
    logits_indices,
    request_slots,
    local_positions,
    prefill_lengths,
    num_logits,
    BLOCK_SIZE,  # noqa: N803 - upstream kernel launch keyword
):
    indices = logits_indices[:num_logits].long()
    slots = request_slots[:num_logits].long()
    local = local_positions[:num_logits]
    pos = positions[indices]
    # Draft slots before the first generated token contain scheduler padding.
    placeholder = (local > 0) & (pos - local < prefill_lengths[slots])
    output_tokens[:num_logits].copy_(input_ids[indices].masked_fill(placeholder, -1))
    output_positions[:num_logits].copy_(pos)


def flatten_sampled(
    output, sampled, sampled_stride, num_sampled, cu_num_logits, num_warps=1
):
    offsets, rows = token_rows(cu_num_logits, output.numel())
    columns = (offsets - cu_num_logits[rows]).long()
    values = sampled[rows, columns.clamp_max(sampled.shape[1] - 1)]
    output.copy_(torch.where(columns < num_sampled[rows], values, output))


def ngram_init(self, vllm_config, device, req_states):
    spec = vllm_config.speculative_config
    assert spec is not None
    assert spec.prompt_lookup_min is not None
    assert spec.prompt_lookup_max is not None
    assert 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max
    self.vllm_config = vllm_config
    self.device = device
    self.req_states = req_states
    self.speculative_config = spec
    self.num_speculative_steps = spec.num_speculative_tokens
    self.min_n = spec.prompt_lookup_min
    self.max_n = spec.prompt_lookup_max
    self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    self.max_model_len = vllm_config.model_config.max_model_len
    self.drafts = torch.zeros(
        (self.max_num_reqs, self.num_speculative_steps),
        dtype=torch.int64,
        device=device,
    )


@torch.inference_mode()
def ngram_propose(
    self,
    input_batch,
    attn_metadata,
    slot_mappings,
    last_hidden_states,
    aux_hidden_states,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    temperature,
    seeds,
    dp_sync_state=None,
    dummy_run=False,
    skip_attn_for_dummy_run=False,
    mm_inputs=None,
    is_profile=False,
    num_speculative_tokens=None,
):
    del (
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_rejected,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state,
        skip_attn_for_dummy_run,
        mm_inputs,
        is_profile,
        num_speculative_tokens,
    )
    num_reqs = input_batch.num_reqs
    out = self.drafts[:num_reqs]
    if dummy_run or num_reqs == 0:
        return out

    slots = input_batch.idx_mapping.long()
    last_tok = last_sampled.view(-1)[slots].to(torch.int64)
    upper = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
    if upper is not None:
        max_len = min(int(upper[:num_reqs].max()) + 2, self.max_model_len)
    else:
        max_len = self.max_model_len

    if max_len <= self.min_n:
        out.copy_(last_tok[:, None].expand(num_reqs, self.num_speculative_steps))
        return out

    device = out.device
    token_ids = self.req_states.all_token_ids.gpu
    seq_lens = self.req_states.total_len.gpu[slots].long()
    hist = token_ids[slots, :max_len]

    suf_offsets = torch.arange(self.max_n, device=device, dtype=torch.int64)
    suf_pos = (seq_lens[:, None] - self.max_n + suf_offsets[None, :]).clamp(
        0, max_len - 1
    )
    suffix = hist.gather(1, suf_pos)

    pos = torch.arange(max_len, device=device, dtype=torch.int64)
    best_n = torch.zeros(num_reqs, device=device, dtype=torch.int64)
    best_pos = torch.zeros(num_reqs, device=device, dtype=torch.int64)

    for n in range(self.min_n, min(self.max_n, max_len - 1) + 1):
        width = max_len - n
        match = pos[:width] <= (seq_lens[:, None] - n - 1)
        suf_start = self.max_n - n
        for j in range(n):
            match &= (
                hist[:, j : j + width] == suffix[:, suf_start + j : suf_start + j + 1]
            )
        # Positive (pos + 1) lets amax pick the rightmost matching position.
        row_best = torch.where(match, pos[:width] + 1, 0).amax(dim=1)
        found = row_best > 0
        best_n = torch.where(found, n, best_n)
        best_pos = torch.where(found, row_best - 1, best_pos)

    eligible = (num_sampled > 0) & (best_n > 0)
    draft_start = best_pos + best_n
    avail = (seq_lens - draft_start).clamp_min(0)
    k_offsets = torch.arange(
        self.num_speculative_steps, device=device, dtype=torch.int64
    )
    gather_pos = (draft_start[:, None] + k_offsets[None, :]).clamp(0, max_len - 1)
    valid = eligible[:, None] & (k_offsets[None, :] < avail[:, None])
    gathered = hist.gather(1, gather_pos).to(torch.int64)
    out.copy_(torch.where(valid, gathered, last_tok[:, None]))
    return out
