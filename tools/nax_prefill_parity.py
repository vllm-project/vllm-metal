#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Manual M5 parity check for unified NAX (single-pass & Split-KV) vs tiled prefill.

Deliberately not wired into CI: no GitHub runner has an M5, and a check that
silently skips itself is worse than no check. Run it on an M5 before touching
``pagedattention_nax.metal`` or the NAX dispatch::

    python tools/nax_prefill_parity.py

Covers every compiled specialization -- {float16, bfloat16} x head_size
{64, 96, 128, 256, 512} x block_size {8, 16, 32} -- in both masking regimes:

``fast``
    Softcap off, no sliding window, sinks off. Reaches the ``tile_no_mask``
    arm and the ``_sk0`` pipeline, whose softmax init is the one that can end
    a row with a zero denominator.
``masked``
    Softcap, sliding window and sinks all on: the per-element mask arm and the
    ``_sk1`` pipeline.

Additional boundary and GQA cases poison unused cache slots with NaNs, exercise
odd/prime GQA ratios (G=1, 3, 5, 6, 7, 8), translated subpages, small sliding
windows (0, 1, 31..65), softcap, and sinks. Every case runs in single-pass mode
(``cores=0``) and, when eligible, also in Split-KV mode (``cores=40``).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import mlx.core as mx

from vllm_metal.attention.block_tables import build_block_tables
from vllm_metal.metal import get_ops

# (query tokens, context tokens) per sequence. One-token rows exercise decode
# passengers in a mixed prefill batch.
SEQS = ((129, 130), (1, 999), (64, 0), (1, 333))
# Full/partial 16-row Q tiles and KV lengths around 32-token boundaries.
BOUNDARY_SEQS = (
    (16, 15),  # 31 KV tokens
    (17, 15),  # 32
    (32, 1),  # 33
    (33, 31),  # 64
    (48, 17),  # 65
    (63, 0),
    (64, 0),
    (64, 1),
    (16, 32),
    (17, 33),
)
Q_HEADS = 32
KV_HEADS = 8

SOFTCAP = 30.0
SLIDING_WINDOW = 64

_DTYPE_EPS = {mx.float16: 2**-10, mx.bfloat16: 2**-7}
MAX_ULP = 2.0
MEAN_ULP = 0.05


@dataclass(frozen=True)
class Case:
    dtype: mx.Dtype
    head_size: int
    block_size: int
    regime: str
    softcap: float = 0.0
    sliding_window: int = -1
    use_sinks: bool = False
    seqs: tuple[tuple[int, int], ...] = SEQS
    poison_padding: bool = False
    q_heads: int = Q_HEADS
    kv_heads: int = KV_HEADS
    cache_page: int = 0
    expect_split_kv: bool = False

    def __str__(self) -> str:
        return (
            f"{str(self.dtype).removeprefix('mlx.core.'):9s} "
            f"h={self.q_heads}/{self.kv_heads} hs={self.head_size:<3d} "
            f"bs={self.block_size:<2d} {self.regime}"
        )


def _cases() -> list[Case]:
    return [
        Case(
            dtype,
            head_size,
            block_size,
            regime,
            softcap=SOFTCAP if regime == "masked" else 0.0,
            sliding_window=SLIDING_WINDOW if regime == "masked" else -1,
            use_sinks=regime == "masked",
        )
        for dtype in (mx.float16, mx.bfloat16)
        for head_size in (64, 96, 128, 256, 512)
        for block_size in (8, 16, 32)
        for regime in ("fast", "masked")
    ]


def _boundary_cases() -> list[Case]:
    cases = []
    for dtype, head_size in ((mx.float16, 128), (mx.bfloat16, 256)):
        for block_size in (8, 16, 32):
            cases.append(
                Case(
                    dtype,
                    head_size,
                    block_size,
                    "boundary-fast",
                    seqs=BOUNDARY_SEQS,
                    poison_padding=True,
                )
            )
        for name, window, softcap, sinks in [
            *[(f"window-{w}", w, 0.0, False) for w in (0, 1, 31, 32, 33, 63, 64, 65)],
            ("softcap", -1, SOFTCAP, False),
            ("sinks", -1, 0.0, True),
        ]:
            cases.append(
                Case(
                    dtype,
                    head_size,
                    16,
                    f"boundary-{name}",
                    softcap=softcap,
                    sliding_window=window,
                    use_sinks=sinks,
                    seqs=BOUNDARY_SEQS,
                    poison_padding=True,
                )
            )
    cases.extend(
        Case(
            dtype,
            head_size,
            16,
            "boundary-fast",
            seqs=BOUNDARY_SEQS,
            poison_padding=True,
        )
        for dtype, head_size in (
            (mx.float16, 64),
            (mx.bfloat16, 96),
            (mx.bfloat16, 512),
        )
    )
    return cases


def _gqa_and_split_cases() -> list[Case]:
    """GQA ratios (1, 3, 5, 6, 7, 8), tails, translated pages, and Split-KV."""
    cases = [
        Case(
            mx.bfloat16,
            256,
            16,
            f"gqa6-q{q}-p{prefix}",
            seqs=((q, prefix),),
            poison_padding=True,
            q_heads=h,
            kv_heads=k,
            expect_split_kv=(k * ((q * (h // k) + 63) // 64) < 80 and prefix >= 256),
        )
        for h, k, q, prefix in [
            (24, 4, 16, 8193),
            (24, 4, 63, 8193),
            (24, 4, 64, 8193),
            (24, 4, 65, 8193),
            (24, 4, 128, 8193),
            (24, 4, 2048, 0),
            (12, 2, 240, 8193),
        ]
    ]
    cases.extend(
        Case(
            mx.bfloat16,
            256,
            32,
            f"gqa8-q{q}-p{prefix}",
            seqs=((q, prefix),),
            poison_padding=True,
            q_heads=h,
            kv_heads=k,
            expect_split_kv=(k * ((q * (h // k) + 63) // 64) < 80 and prefix >= 256),
        )
        for h, k, q, prefix in [
            (16, 2, 10, 8193),
            (16, 2, 16, 8193),
            (16, 2, 65, 8193),
            (16, 2, 144, 8193),
            (16, 2, 2048, 0),
        ]
    )
    # Odd/prime GQA ratios, translated subpages, D512/D64/D96 Split-KV + masks.
    cases.extend(
        [
            Case(
                mx.bfloat16,
                128,
                16,
                "mha-g1-split",
                seqs=((8, 2048),),
                poison_padding=True,
                q_heads=8,
                kv_heads=8,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                128,
                16,
                "gqa3-masked-split",
                softcap=SOFTCAP,
                sliding_window=1024,
                use_sinks=True,
                seqs=((20, 4097),),
                poison_padding=True,
                q_heads=24,
                kv_heads=8,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                128,
                16,
                "gqa5-prime-split",
                use_sinks=True,
                seqs=((13, 2049), (7, 1025)),
                poison_padding=True,
                q_heads=20,
                kv_heads=4,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                256,
                16,
                "gqa7-prime-split",
                softcap=SOFTCAP,
                sliding_window=512,
                use_sinks=True,
                seqs=((11, 2048),),
                poison_padding=True,
                q_heads=14,
                kv_heads=2,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                256,
                16,
                "translated-subpage-split",
                seqs=((144, 8193),),
                poison_padding=True,
                q_heads=24,
                kv_heads=4,
                cache_page=784,
                expect_split_kv=True,
            ),
            Case(
                mx.float16,
                128,
                8,
                "fp16-d128-bs8-split",
                seqs=((16, 4096),),
                poison_padding=True,
                q_heads=32,
                kv_heads=8,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                64,
                16,
                "d64-split",
                seqs=((16, 4097),),
                poison_padding=True,
                q_heads=24,
                kv_heads=4,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                96,
                16,
                "d96-split",
                seqs=((16, 4097),),
                poison_padding=True,
                q_heads=24,
                kv_heads=4,
                expect_split_kv=True,
            ),
            Case(
                mx.bfloat16,
                512,
                16,
                "d512-split",
                use_sinks=True,
                seqs=((16, 4097),),
                poison_padding=True,
                q_heads=16,
                kv_heads=4,
                expect_split_kv=True,
            ),
        ]
    )
    return cases


def _build_case(case: Case):
    mx.random.seed(3)
    block_size, head_size = case.cache_page or case.block_size, case.head_size
    totals = [q + c for q, c in case.seqs]
    blocks_per = [(t + block_size - 1) // block_size for t in totals]
    num_blocks = sum(blocks_per) + 1  # block 0 is padding

    shape = (num_blocks, block_size, case.kv_heads, head_size)
    key_cache = mx.random.normal(shape).astype(case.dtype)
    value_cache = mx.random.normal(shape).astype(case.dtype)
    query = (
        mx.random.normal((sum(q for q, _ in case.seqs), case.q_heads, head_size)) * 0.5
    ).astype(case.dtype)

    block_ids = [*range(1, num_blocks, 2), *range(2, num_blocks, 2)]
    rows, offset = [], 0
    for count in blocks_per:
        rows.append(block_ids[offset : offset + count])
        offset += count
    if case.poison_padding:
        valid_lens = [0] * num_blocks
        for total, row in zip(totals, rows, strict=True):
            for logical_block, physical_block in enumerate(row):
                valid_lens[physical_block] = min(
                    block_size, total - logical_block * block_size
                )
        valid = mx.arange(block_size)[None, :] < mx.array(valid_lens)[:, None]
        valid = valid[:, :, None, None]
        padding = mx.array(float("nan"), dtype=case.dtype)
        key_cache = mx.where(valid, key_cache, padding)
        value_cache = mx.where(valid, value_cache, padding)
    if case.q_heads // case.kv_heads in (6, 8):
        kv = mx.stack((key_cache, value_cache), axis=3)
        key_cache, value_cache = kv[:, :, :, 0, :], kv[:, :, :, 1, :]
    max_blocks = max(blocks_per)
    block_tables = mx.array(
        [row + [0] * (max_blocks - len(row)) for row in rows], dtype=mx.int32
    )
    if case.cache_page:
        block_tables, kernel_page = build_block_tables(rows, case.cache_page)
        assert kernel_page == case.block_size
    seq_lens = mx.array(totals, dtype=mx.int32)
    cu_seqlens = mx.array(
        [0, *mx.cumsum(mx.array([q for q, _ in case.seqs], dtype=mx.int32)).tolist()],
        dtype=mx.int32,
    )
    sinks = (
        (mx.random.normal((case.q_heads,)) * 0.5).astype(mx.float32)
        if case.use_sinks
        else None
    )
    mx.eval(key_cache, value_cache, query, block_tables, seq_lens, cu_seqlens)
    if sinks is not None:
        mx.eval(sinks)
    return key_cache, value_cache, query, block_tables, seq_lens, cu_seqlens, sinks


def _run(ops, case: Case, built, *, enabled: bool) -> tuple[mx.array, str, int]:
    key_cache, value_cache, query, block_tables, seq_lens, cu_seqlens, sinks = built
    ops.set_nax_enabled(enabled)
    out = ops.paged_attention_primitive(
        query,
        key_cache,
        value_cache,
        case.kv_heads,
        case.head_size**-0.5,
        case.softcap,
        block_tables,
        seq_lens,
        cu_seqlens,
        case.block_size,
        max(int(x) for x in seq_lens.tolist()),
        case.sliding_window,
        sinks=sinks,
    )
    mx.eval(out)
    return (
        out.astype(mx.float32),
        ops.last_paged_dispatch(),
        ops.last_nax_split_kv(),
    )


def _compare(case: Case, nax: mx.array, tiled: mx.array) -> tuple[bool, str]:
    delta = mx.abs(nax - tiled)
    abs_err = delta.max().item()
    ulp = _DTYPE_EPS[case.dtype] * max(mx.abs(tiled).max().item(), 1.0)
    max_ulp = abs_err / ulp
    mean_ulp = delta.mean().item() / ulp

    if not math.isfinite(abs_err):
        return False, f"non-finite output (abs={abs_err})"
    detail = f"max={max_ulp:.2f}ulp mean={mean_ulp:.4f}ulp"
    if max_ulp > MAX_ULP or mean_ulp > MEAN_ULP:
        return False, f"{detail} exceeds bound"
    return True, detail


def _check(ops, case: Case) -> tuple[bool, str]:
    built = _build_case(case)
    tiled, tiled_dispatch, _ = _run(ops, case, built, enabled=False)
    if tiled_dispatch != "tiled_prefill":
        return False, f"unexpected dispatch: tiled={tiled_dispatch}"

    details = []
    modes = (0, 40) if case.expect_split_kv else (0,)
    try:
        for cores in modes:
            ops._override_detected_gpu_core_count_for_test(cores)
            nax, nax_dispatch, splits = _run(ops, case, built, enabled=True)
            if nax_dispatch != "nax_prefill":
                return False, f"cores={cores}: unexpected dispatch NAX={nax_dispatch}"
            if cores == 0 and splits != 1:
                return False, f"cores=0: expected splits=1, got {splits}"
            if cores > 0 and splits <= 1:
                return (
                    False,
                    f"cores={cores}: expected Split-KV (splits>1), got {splits}",
                )
            mx.eval(nax, tiled)
            ok, detail = _compare(case, nax, tiled)
            details.append(f"{nax_dispatch}/s{splits}: {detail}")
            if not ok:
                return False, "; ".join(details)
    finally:
        ops._override_detected_gpu_core_count_for_test(-1)
    return True, "; ".join(details)


def main() -> int:
    ops = get_ops()
    if not (ops.nax_supported() and ops.nax_ready()):
        print(
            "NAX is unavailable; run this check on an M5 with the NAX metallib.",
            file=sys.stderr,
        )
        return 2

    cases = _cases() + _boundary_cases() + _gqa_and_split_cases()
    failures = []
    previous_diagnostics = ops._set_paged_dispatch_diagnostics(True)
    try:
        for case in cases:
            ok, detail = _check(ops, case)
            print(f"{'ok  ' if ok else 'FAIL'} {case}  {detail}")
            if not ok:
                failures.append(f"{case}: {detail}")
    finally:
        ops.set_nax_enabled(True)
        ops._set_paged_dispatch_diagnostics(previous_diagnostics)

    if failures:
        print(
            f"\nPARITY FAIL ({len(failures)} case(s), "
            f"limits max={MAX_ULP:.3g}ulp mean={MEAN_ULP:.3g}ulp):",
            file=sys.stderr,
        )
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    split_cases = sum(case.expect_split_kv for case in cases)
    print(
        f"\nPARITY PASS ({len(cases)} cases, {split_cases} verified in both "
        f"single-pass and Split-KV)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
