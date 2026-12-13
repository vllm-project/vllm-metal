# SPDX-License-Identifier: Apache-2.0
"""End-to-end correctness of paged prefix caching (issue #182).

Sends a batch of prompts that share a long prefix (>= one KV block of
16 tokens) twice through ``vllm.LLM`` with prefix caching enabled.  The
first ``generate`` populates the cache; the second triggers cache hits
that walk the model_runner's ``start_pos > 0`` path because the upstream
scheduler reports ``num_computed_tokens > 0``.

Three assertions (in code order) for both single-step and chunked prefill:
  0. Spy reach — the ``model_runner.prepare_grouped`` patch fired during
     priming. The first cold prefill's size confirms whether the prompt
     was split across steps.
  1. Cache-hit reach — the first prefill in the second pass is issued
     with ``start_pos > 0``. The position observed by ``prepare_grouped``
     must match the first replayed request's ``num_cached_tokens``.
     Later chunks can start past zero even without a prefix cache hit.
  2. Determinism — second pass produces identical tokens to the first
     (greedy, same prompts).  A broken cache-hit path that still
     reaches the branch surfaces as a token mismatch.

The LLM body runs in a spawned child process (``multiprocessing`` with
the ``spawn`` start method) so Metal device init happens in a fresh
interpreter.  Required on Metal because:
  - ``fork`` inherits the parent's Metal context and segfaults
    (Metal is not fork-safe).
  - Other engines in the parent pytest process can retain MLX wired
    buffers and leave no room for this test's KV cache.
"""

from __future__ import annotations

import os

import pytest

MODEL_NAME = "Qwen/Qwen3-0.6B"
GPU_MEMORY_UTILIZATION = 0.2

# Long shared prefix (~30 tokens — comfortably more than the 16-token
# Metal block size, so the upstream scheduler hashes at least one block
# and prefix cache lookups can succeed).
SHARED_PREFIX = (
    "Once upon a time in a far away kingdom there was a great king "
    "named Aragorn who ruled the land of Gondor with wisdom and "
    "grace, and his people loved him dearly because "
)
PROMPTS = [
    SHARED_PREFIX + "the queen agreed.",
    SHARED_PREFIX + "the people prospered.",
    SHARED_PREFIX + "the ravens watched silently.",
]
MAX_TOKENS = 10


def _run_prefix_cache_correctness(chunked: bool) -> None:
    """Body of the e2e test — runs in a spawned child process."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from vllm import LLM, SamplingParams

    from vllm_metal.v1 import model_runner

    prefills: list[tuple[int, int]] = []
    orig_prepare = model_runner.prepare_grouped

    # Only the leading two arguments are this spy's contract; the rest pass
    # straight through, so adding a parameter to prepare_grouped cannot
    # silently unhook the test again (#534 added merge_verify_windows and
    # did exactly that).
    def patched_prepare(decode_requests, prefill_requests, *args, **kwargs):
        for _, num_tokens, start_pos in prefill_requests:
            prefills.append((start_pos, num_tokens))
        return orig_prepare(decode_requests, prefill_requests, *args, **kwargs)

    model_runner.prepare_grouped = patched_prepare

    try:
        llm = LLM(
            model=MODEL_NAME,
            max_model_len=512,
            max_num_seqs=1,
            max_num_batched_tokens=16 if chunked else 512,
            enable_prefix_caching=True,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        )
        sp = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        out_first = llm.generate(PROMPTS, sp)

        # With max_num_seqs=1, the first prefill belongs to the first prompt.
        assert prefills, "Missing prefill during priming"
        start, size = prefills[0]
        # Only the first prompt is guaranteed to start cold. Later prompts
        # can already reuse its shared prefix during this same generate() call.
        assert start == 0
        assert out_first[0].num_cached_tokens == 0

        # A shorter first step leaves prompt tokens for a later chunk.
        prompt_ids = out_first[0].prompt_token_ids
        assert prompt_ids is not None
        assert (size < len(prompt_ids)) == chunked

        # Keep only replay observations so prefills[0] is the first replay step.
        prefills.clear()
        out_second = llm.generate(PROMPTS, sp)
    finally:
        model_runner.prepare_grouped = orig_prepare

    # Require a reported prefix hit. Later chunks can start past zero
    # even when the request computed every token itself.
    cached = out_second[0].num_cached_tokens
    assert cached is not None and cached > 0, f"Expected a prefix hit, got {cached=}"

    # The first start_pos observed by Metal must skip exactly the number
    # of tokens vLLM reports as cached.
    assert prefills, "Missing prefill during replay"
    assert prefills[0][0] == cached

    # Determinism: greedy decode of the same prompts must produce the
    # same tokens whether or not the prefix was served from cache.
    mismatches = []
    for o1, o2 in zip(out_first, out_second, strict=True):
        toks1 = list(o1.outputs[0].token_ids)
        toks2 = list(o2.outputs[0].token_ids)
        if toks1 != toks2:
            mismatches.append(
                f"  prompt: {o1.prompt!r}\n"
                f"    first  pass tokens: {toks1}\n"
                f"    second pass tokens: {toks2}"
            )
    if mismatches:
        raise AssertionError(
            "Cache-hit path produced different tokens than the priming pass:\n"
            + "\n".join(mismatches)
        )


@pytest.mark.slow
@pytest.mark.parametrize("chunked", [False, True], ids=["single-step", "chunked"])
def test_prefix_cache_hit_path_correctness(run_in_spawn_process, chunked: bool) -> None:
    run_in_spawn_process(_run_prefix_cache_correctness, chunked)
