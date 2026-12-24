# SPDX-License-Identifier: Apache-2.0
"""MLX-native quantized GGUF tensors that compute with their packed weights.

``GGUFMLXQuantizedTensor`` repacks a GGUF tensor's raw block bytes into the
affine, group-32 representation that ``mx.quantized_matmul`` already consumes:
a ``uint32`` packed ``qweight`` alongside ``scales`` and ``biases``. It wraps
that triple in an explicit, validated contract and exposes
:meth:`~GGUFMLXQuantizedTensor.matmul` /
:meth:`~GGUFMLXQuantizedTensor.embedding`, which run on the packed weights so
supported weights never get expanded into a dense copy.

Q8_0, Q4_0/Q4_1, and Q5_0/Q5_1 blocks carry one fp16 scale (and Q4_1/Q5_1 one
fp16 min) per 32 weights, so their triple stores ``float16`` scales/biases.
Q8_0/Q4_0/Q4_1 triples are byte for byte what MLX's own GGUF repack in
``mx.load`` produces (it cannot read Q5_0/Q5_1). Q4_K and Q5_K sub-blocks are
also 32 wide, but their scales are the fp32 products ``d*sc`` / ``-dmin*m``, so
those triples store ``float32`` to reproduce ``gguf.quants.dequantize`` bit for
bit (#761). Q4_K linear layers can share four identical pairs per 128 weights.
K-quants with 16-element sub-groups (Q6_K/Q3_K/Q2_K) cannot repack, since MLX
has no group_size=16 kernels, and stay out of scope for this path.

IQ4_NL and IQ4_XS nibbles index llama.cpp's 16-entry int8 codebook, which is
not affine in the nibble. Storing the codebook value plus 128 as an 8-bit code
is, with ``bias = -128*scale``. IQ3_S grid values are odd magnitudes 1..15
with a sign bit, so the signed value is ``2m-15`` for a 4-bit code ``m``.

TQ1_0 blocks hold 256 ternary weights (-1, 0, +1) with one fp16 scale. They
repack into MLX's 2-bit affine form with group size 128: each 256-element
block becomes two groups sharing the fp16 scale, trit ``t`` becomes code
``t + 1``, and ``bias = -scale``.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import IQ3_S, IQ4_NL

# qtypes that repack into MLX's affine representation, with their bit widths.
_BITS: dict[GGMLQuantizationType, int] = {
    GGMLQuantizationType.Q8_0: 8,
    GGMLQuantizationType.Q4_0: 4,
    GGMLQuantizationType.Q4_1: 4,
    GGMLQuantizationType.Q5_0: 5,
    GGMLQuantizationType.Q5_1: 5,
    GGMLQuantizationType.Q4_K: 4,
    GGMLQuantizationType.Q5_K: 5,
    GGMLQuantizationType.IQ4_NL: 8,
    GGMLQuantizationType.IQ4_XS: 8,
    GGMLQuantizationType.IQ3_S: 4,
    GGMLQuantizationType.TQ1_0: 2,
}
AFFINE_GGUF_TYPES = frozenset(_BITS)

# Sub-block scales are fp32 products; the other qtypes store the file's fp16 scale.
_FP32_SCALE_TYPES = frozenset(
    {
        GGMLQuantizationType.Q4_K,
        GGMLQuantizationType.Q5_K,
        GGMLQuantizationType.IQ4_XS,
        GGMLQuantizationType.IQ3_S,
    }
)

# 8-bit code for each IQ4 nibble: its int8 codebook value plus 128.
_IQ4_CODES = mx.array(np.array(IQ4_NL.kvalues, dtype=np.int16) + 128, dtype=mx.uint8)

# IQ3_S grid: 512 rows of four unsigned magnitudes, indexed by a 9-bit code.
IQ3_S.init_grid()
_IQ3S_GRID = mx.array(np.asarray(IQ3_S.grid, dtype=np.uint8).reshape(-1, 4))

# The raw GGUF repack starts with 32 weights per affine group, except TQ1_0,
# whose 256-element block carries one scale and therefore repacks as two
# 128-element groups.
_GROUP_SIZE = 32
_GROUP_SIZES: dict[GGMLQuantizationType, int] = {
    GGMLQuantizationType.TQ1_0: 128,
}
_QUANT_MODE = "affine"


def _group_size(qweight_type: GGMLQuantizationType) -> int:
    """MLX affine group size for a repacked qtype."""
    return _GROUP_SIZES.get(qweight_type, _GROUP_SIZE)


# Rows repack in chunks of about this many weights so the repack temporaries
# stay bounded on large embedding tables (#773).
_REPACK_CHUNK_ELEMENTS = 1 << 24


@dataclass(frozen=True, eq=False)
class GGUFMLXQuantizedTensor:
    """An MLX-native quantized GGUF weight that computes with its packed data.

    The contract consumers can rely on:

    * ``qweight`` — ``uint32`` packed weights, 2-D, shape :attr:`packed_shape`.
    * ``scales`` / ``biases`` — shape ``(out_features, in_features //
      group_size)``; ``float32`` for Q4_K/Q5_K/IQ4_XS/IQ3_S (required for a
      bit-exact sub-block repack, #761) and ``float16`` for
      Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/TQ1_0.
    * ``qweight_type`` — a ``gguf.GGMLQuantizationType`` in
      :data:`AFFINE_GGUF_TYPES`.
    * logical weight is ``(out_features, in_features)``; :attr:`group_size` is
      128 for TQ1_0, 32 otherwise, or 128 for a Q4_K matrix with repeated
      affine parameters; :attr:`bits` is 8 for Q8_0/IQ4_NL/IQ4_XS, 5 for
      Q5_0/Q5_1/Q5_K, 4 for Q4_0/Q4_1/Q4_K/IQ3_S, 2 for TQ1_0.
    * activations: :meth:`matmul` accepts float16/bfloat16/float32 ``x`` and
      returns ``x``'s dtype; :meth:`embedding` returns an explicit ``output_dtype``.

    Construct directly when you already hold the affine arrays (e.g. a row slice
    of another tensor), or via :meth:`from_raw_blocks` from a tensor's raw GGUF
    block bytes.
    """

    qweight: mx.array
    scales: mx.array
    biases: mx.array
    qweight_type: GGMLQuantizationType
    group_size: int = _GROUP_SIZE

    def __post_init__(self) -> None:
        # Coerce ints to the enum (rejecting unsupported qtypes), then validate
        # the arrays, since this is built straight from GGUF file data.
        object.__setattr__(
            self, "qweight_type", self._normalize_qtype(self.qweight_type)
        )
        self._validate_contract()

    @staticmethod
    def _normalize_qtype(value: GGMLQuantizationType | int) -> GGMLQuantizationType:
        """Coerce to a ``GGMLQuantizationType`` and require a supported qtype."""
        try:
            qweight_type = GGMLQuantizationType(value)
        except ValueError as exc:
            raise ValueError(f"Unknown GGUF quantization type: {value!r}") from exc
        if qweight_type in _BITS:
            return qweight_type
        supported = ", ".join(t.name for t in _BITS)
        raise ValueError(
            f"Unsupported GGUF quantization type for the MLX-native path: "
            f"{qweight_type.name}. Supported qtypes: {supported}."
        )

    def _validate_contract(self) -> None:
        """Validate dtypes and the affine packing shapes against the contract."""
        bits = _BITS[self.qweight_type]
        if self.qweight.dtype != mx.uint32:
            raise ValueError(
                f"{self.qweight_type.name} qweight must be uint32, "
                f"got {self.qweight.dtype}"
            )
        if self.qweight_type in _FP32_SCALE_TYPES:
            expected, expected_name = mx.float32, "float32"
        else:
            expected, expected_name = mx.float16, "float16"
        for name, arr in (("scales", self.scales), ("biases", self.biases)):
            if arr.dtype != expected:
                raise ValueError(
                    f"{self.qweight_type.name} {name} must be {expected_name}, "
                    f"got {arr.dtype}"
                )
        if self.qweight.ndim != 2 or self.scales.ndim != 2 or self.biases.ndim != 2:
            raise ValueError(
                f"{self.qweight_type.name} qweight/scales/biases must be 2-D, got "
                f"{self.qweight.shape}, {self.scales.shape}, {self.biases.shape}"
            )
        if self.scales.shape != self.biases.shape:
            raise ValueError(
                f"{self.qweight_type.name} scales {self.scales.shape} and biases "
                f"{self.biases.shape} must have the same shape"
            )

        out_features, packed_in = self.qweight.shape
        scale_rows, num_groups = self.scales.shape
        if scale_rows != out_features:
            raise ValueError(
                f"{self.qweight_type.name} scales rows {scale_rows} must match "
                f"qweight rows {out_features}"
            )
        if self.group_size != _group_size(self.qweight_type) and not (
            self.qweight_type == GGMLQuantizationType.Q4_K and self.group_size == 128
        ):
            raise ValueError(
                f"Unexpected affine group size {self.group_size} for "
                f"{self.qweight_type.name}"
            )
        # affine packing: a group of `group_size` weights is `group_size * bits`
        # bits, i.e. that many bits / 32 uint32 words, so the packed inner dim
        # is num_groups * words_per_group.
        expected_words = num_groups * self.group_size * bits // 32
        if packed_in != expected_words:
            raise ValueError(
                f"{self.qweight_type.name} packed inner dim {packed_in} is "
                f"inconsistent with {num_groups} groups of {self.group_size} at "
                f"{bits} bits (expected {expected_words})"
            )
        if num_groups < 1:
            raise ValueError(
                f"{self.qweight_type.name} must have at least one group, "
                f"got scales shape {self.scales.shape}"
            )

    @classmethod
    def from_raw_blocks(
        cls,
        block_data: np.ndarray,
        logical_shape: tuple[int, int],
        qweight_type: GGMLQuantizationType,
        *,
        evaluate: bool = True,
    ) -> GGUFMLXQuantizedTensor:
        """Repack a tensor's raw GGUF block bytes into the affine triple.

        ``block_data`` is the tensor's byte payload as stored in the file
        (``uint8``, ``gguf.GGUFReader`` order); ``logical_shape`` is
        ``(out_features, in_features)``. The raw source is validated before
        any transform, so a malformed payload fails with a source-aware error
        instead of being reshaped into the expected layout. With ``evaluate``
        False the repack stays lazy and runs with the graph that first uses
        the tensor.
        """
        qweight_type = cls._normalize_qtype(qweight_type)
        if len(logical_shape) != 2 or any(dim < 1 for dim in logical_shape):
            raise ValueError(
                f"{qweight_type.name} logical_shape must be 2-D and positive, "
                f"got {logical_shape}"
            )
        out_features, in_features = logical_shape
        block_elems, block_bytes = GGML_QUANT_SIZES[qweight_type]
        if in_features % block_elems:
            raise ValueError(
                f"{qweight_type.name} in_features {in_features} is not a "
                f"multiple of the {block_elems}-element superblock"
            )
        if block_data.dtype != np.uint8:
            raise ValueError(
                f"{qweight_type.name} raw block data must be uint8, "
                f"got {block_data.dtype}"
            )
        expected_bytes = out_features * (in_features // block_elems) * block_bytes
        if block_data.size != expected_bytes:
            raise ValueError(
                f"{qweight_type.name} raw block data has {block_data.size} "
                f"bytes; logical shape {logical_shape} needs {expected_bytes}"
            )

        parse = {
            GGMLQuantizationType.Q8_0: cls._parse_q8_0,
            GGMLQuantizationType.Q4_0: cls._parse_q4_0,
            GGMLQuantizationType.Q4_1: cls._parse_q4_1,
            GGMLQuantizationType.Q5_0: cls._parse_q5_0,
            GGMLQuantizationType.Q5_1: cls._parse_q5_1,
            GGMLQuantizationType.Q4_K: cls._parse_q4_k,
            GGMLQuantizationType.Q5_K: cls._parse_q5_k,
            GGMLQuantizationType.IQ4_NL: cls._parse_iq4_nl,
            GGMLQuantizationType.IQ4_XS: cls._parse_iq4_xs,
            GGMLQuantizationType.IQ3_S: cls._parse_iq3_s,
            GGMLQuantizationType.TQ1_0: cls._parse_tq1_0,
        }[qweight_type]
        bits = _BITS[qweight_type]
        group_size = _group_size(qweight_type)
        num_groups = in_features // group_size
        words_per_group = group_size * bits // 32
        scale_dtype = mx.float32 if qweight_type in _FP32_SCALE_TYPES else mx.float16
        rows = np.ascontiguousarray(block_data).reshape(out_features, -1)
        qweight = mx.zeros((out_features, num_groups * words_per_group), mx.uint32)
        scales = mx.zeros((out_features, num_groups), scale_dtype)
        biases = mx.zeros((out_features, num_groups), scale_dtype)
        chunk_rows = max(1, _REPACK_CHUNK_ELEMENTS // in_features)
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            codes, chunk_scales, chunk_biases = parse(
                mx.array(rows[start:stop]).reshape(-1, block_bytes)
            )
            qweight[start:stop] = cls._pack_codes_le(
                codes.reshape(stop - start, in_features), bits
            )
            scales[start:stop] = chunk_scales.reshape(stop - start, num_groups)
            biases[start:stop] = chunk_biases.reshape(stop - start, num_groups)
            if evaluate:
                # Evaluating per chunk writes it in place and frees its temporaries.
                mx.eval(qweight, scales, biases)
        return cls(
            qweight=qweight,
            scales=scales,
            biases=biases,
            qweight_type=qweight_type,
            group_size=group_size,
        )

    @staticmethod
    def _parse_q8_0(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 34-byte Q8_0 blocks (fp16 ``d``, 32 int8 ``q``; ``w = d*q``).

        Flipping the sign bit turns each int8 into the unsigned code ``q+128``,
        so ``scale = d`` and ``bias = -128*d``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        codes = blocks[:, 2:34] ^ 0x80
        return codes, d, d * -128

    @staticmethod
    def _split_nibbles(nibbles: mx.array) -> mx.array:
        """Split packed nibble bytes along the last axis into low then high codes."""
        return mx.concatenate([nibbles & 0x0F, nibbles >> 4], axis=-1)

    @staticmethod
    def _parse_q4_0(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 18-byte Q4_0 blocks (fp16 ``d``, 16 nibble bytes).

        Byte ``j`` holds element ``j`` in its low nibble and element ``j+16``
        in its high nibble; ``w = d*(q-8)``, so ``scale = d`` and ``bias = -8*d``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        codes = GGUFMLXQuantizedTensor._split_nibbles(blocks[:, 2:18])
        return codes, d, d * -8

    @staticmethod
    def _parse_q4_1(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 20-byte Q4_1 blocks (fp16 ``d``, fp16 ``m``, 16 nibble bytes).

        The nibble order matches Q4_0 and ``w = d*q + m``, so ``scale = d`` and
        ``bias = m``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        m = blocks[:, 2:4].view(mx.float16)
        codes = GGUFMLXQuantizedTensor._split_nibbles(blocks[:, 4:20])
        return codes, d, m

    @staticmethod
    def _parse_q5_0(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 22-byte Q5_0 blocks (fp16 ``d``, 4 ``qh`` bytes, 16 nibble bytes).

        ``w = d*(q-16)`` for the 5-bit code ``q``, so ``scale = d`` and
        ``bias = -16*d``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        low = GGUFMLXQuantizedTensor._split_nibbles(blocks[:, 6:22])
        codes = GGUFMLXQuantizedTensor._join_fifth_bits(low, blocks[:, 2:6])
        return codes, d, d * -16

    @staticmethod
    def _parse_q5_1(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 24-byte Q5_1 blocks (fp16 ``d``/``m``, 4 ``qh``, 16 nibble bytes).

        The codes match Q5_0 and ``w = d*q + m``, so ``scale = d`` and
        ``bias = m``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        m = blocks[:, 2:4].view(mx.float16)
        low = GGUFMLXQuantizedTensor._split_nibbles(blocks[:, 8:24])
        codes = GGUFMLXQuantizedTensor._join_fifth_bits(low, blocks[:, 4:8])
        return codes, d, m

    @staticmethod
    def _join_fifth_bits(low: mx.array, qh: mx.array) -> mx.array:
        """Add the fifth bits packed in ``qh`` to the 4-bit codes ``low``.

        ``qh`` holds the 4 bytes of a little-endian ``uint32`` whose bit ``i``
        is element ``i``'s fifth bit, i.e. bit ``i % 8`` of byte ``i // 8``.
        """
        byte_bits = mx.arange(8, dtype=mx.uint8)
        high = ((qh[:, :, None] >> byte_bits) & 1).reshape(qh.shape[0], 32)
        return low | (high << 4)

    @staticmethod
    def _parse_q4_k(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split Q4_K superblocks into 4-bit codes and fp32 group-32 affine.

        Each 144-byte superblock holds 256 weights: fp16 ``d`` and ``dmin``,
        twelve bytes packing eight 6-bit sub-scales/mins, then the 128 nibble
        bytes. A weight decodes as ``d*sc*q - dmin*m``, so per group
        ``scale = d*sc`` and ``bias = -dmin*m``.
        """
        scales, biases = GGUFMLXQuantizedTensor._parse_kquant_scale_mins(blocks)
        codes = GGUFMLXQuantizedTensor._split_nibble_chunks(blocks[:, 16:144])
        return codes, scales, biases

    @staticmethod
    def _parse_q5_k(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split Q5_K superblocks into 5-bit codes and fp32 group-32 affine.

        A 176-byte superblock is the Q4_K header (``d``, ``dmin``, the 6-bit
        sub-scales/mins) plus 32 high-bit bytes ``qh`` and the same 128
        nibble bytes: element ``e`` of group ``g`` takes bit ``g`` of
        ``qh[e]`` as its fifth bit.
        """
        scales, biases = GGUFMLXQuantizedTensor._parse_kquant_scale_mins(blocks)
        low = GGUFMLXQuantizedTensor._split_nibble_chunks(blocks[:, 48:176])
        qh = blocks[:, 16:48]
        group_bits = mx.arange(8, dtype=mx.uint8)[None, :, None]
        high = ((qh[:, None, :] >> group_bits) & 1) << 4
        return low | high, scales, biases

    @staticmethod
    def _parse_iq4_nl(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 18-byte IQ4_NL blocks (fp16 ``d``, 16 nibble bytes).

        The nibble order matches Q4_0 and ``w = d*kvalues[q]``, so the code is
        ``kvalues[q]+128`` with ``scale = d`` and ``bias = -128*d``.
        """
        d = blocks[:, 0:2].view(mx.float16)
        nibbles = GGUFMLXQuantizedTensor._split_nibbles(blocks[:, 2:18])
        return _IQ4_CODES[nibbles], d, d * -128

    @staticmethod
    def _parse_iq4_xs(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split IQ4_XS superblocks into 8-bit codes and fp32 group-32 affine.

        A 136-byte superblock holds 256 weights: fp16 ``d``, a ``uint16``
        ``scales_h``, four ``scales_l`` bytes, then eight 16-byte sub-blocks
        in IQ4_NL nibble order. Sub-block ``j`` decodes as
        ``d*(ls-32)*kvalues[q]``, where ``ls`` is nibble ``j`` of ``scales_l``
        plus bits ``2j..2j+1`` of ``scales_h`` shifted up by four.
        """
        n_blocks = blocks.shape[0]
        d = blocks[:, 0:2].view(mx.float16).astype(mx.float32)
        scales_h = blocks[:, 2:4].view(mx.uint16)
        scales_l = blocks[:, 4:8]
        low = mx.stack([scales_l & 0x0F, scales_l >> 4], axis=-1).reshape(n_blocks, 8)
        high = (scales_h >> (2 * mx.arange(8, dtype=mx.uint16))) & 3
        sub_scales = (low.astype(mx.int32) | (high.astype(mx.int32) << 4)) - 32
        scales = d * sub_scales.astype(mx.float32)
        nibbles = GGUFMLXQuantizedTensor._split_nibbles(
            blocks[:, 8:136].reshape(n_blocks, 8, 16)
        )
        return _IQ4_CODES[nibbles], scales, scales * -128

    @staticmethod
    def _parse_iq3_s(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split IQ3_S superblocks into 4-bit codes and fp32 group-32 affine.

        A 110-byte superblock holds 256 weights: fp16 ``d``, 64 ``qs`` bytes,
        8 ``qh`` bytes, 32 sign bytes, then 4 scale bytes. Grid row
        ``qs[i] | qh_bit[i] << 8`` gives weights ``4i..4i+3``, sign bit ``e``
        negates weight ``e``, and group ``j`` scales by ``d*(1+2*nibble_j)``.
        A signed magnitude ``v`` becomes code ``(15+v)/2``, so
        ``scale = 2*db`` and ``bias = -15*db``.
        """
        n_blocks = blocks.shape[0]
        d = blocks[:, 0:2].view(mx.float16).astype(mx.float32)
        bit_shifts = mx.arange(8, dtype=mx.uint8)
        qh_bits = ((blocks[:, 66:74, None] >> bit_shifts) & 1).reshape(n_blocks, 64)
        grid_rows = blocks[:, 2:66].astype(mx.uint16) | (qh_bits.astype(mx.uint16) << 8)
        magnitudes = _IQ3S_GRID[grid_rows].reshape(n_blocks, 256)
        negative = ((blocks[:, 74:106, None] >> bit_shifts) & 1).reshape(n_blocks, 256)
        codes = mx.where(negative, 15 - magnitudes, 15 + magnitudes) >> 1
        scale_bytes = blocks[:, 106:110]
        nibbles = mx.stack([scale_bytes & 0x0F, scale_bytes >> 4], axis=-1)
        group_scales = d * (1 + 2 * nibbles.reshape(n_blocks, 8).astype(mx.float32))
        return codes, group_scales * 2, group_scales * -15

    @staticmethod
    def _parse_tq1_0(blocks: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Split 54-byte TQ1_0 ternary blocks into 2-bit codes and group-128 affine.

        A block holds 48 ``qs`` bytes, 4 ``qh`` bytes and an fp16 scale ``d``.
        Elements ``r < 160``, ``160 <= r < 240`` and ``r >= 240`` come from
        ``qs`` (5 trits per byte), ``qs[32:]`` (5 trits per byte) and ``qh``
        (4 trits per byte). A trit is ``q = uint8(byte * 3**n)``, ``((q*3)>>8)-1``;
        code ``q' = ((q*3)>>8)`` is ``trit + 1`` in 0..2. Both 128-element
        halves of the block share scale ``d`` and bias ``-d``.
        """
        n_blocks = blocks.shape[0]
        qs = blocks[:, :48]
        qh = blocks[:, 48:52]
        d = blocks[:, 52:54].view(mx.float16)

        def decode_codes(part: mx.array, n_trits: int) -> mx.array:
            pows = mx.array([1, 3, 9, 27, 81][:n_trits], dtype=mx.int32)
            product = (part[:, None, :].astype(mx.int32) * pows[None, :, None]) & 0xFF
            return ((product * 3) >> 8).reshape(n_blocks, -1)

        codes = mx.concatenate(
            [
                decode_codes(qs[:, :32], 5),
                decode_codes(qs[:, 32:48], 5),
                decode_codes(qh, 4),
            ],
            axis=-1,
        ).astype(mx.uint8)
        scales = mx.concatenate([d, d], axis=-1)
        return codes, scales, -scales

    @staticmethod
    def _parse_kquant_scale_mins(blocks: mx.array) -> tuple[mx.array, mx.array]:
        """Decode the shared K-quant header into fp32 group scales/biases."""
        d = blocks[:, 0:2].view(mx.float16).astype(mx.float32)
        dmin = blocks[:, 2:4].view(mx.float16).astype(mx.float32)
        packed = blocks[:, 4:16]
        sub_scales = mx.concatenate(
            [
                packed[:, 0:4] & 0x3F,
                (packed[:, 8:12] & 0x0F) | ((packed[:, 0:4] >> 6) << 4),
            ],
            axis=1,
        ).astype(mx.float32)
        sub_mins = mx.concatenate(
            [
                packed[:, 4:8] & 0x3F,
                (packed[:, 8:12] >> 4) | ((packed[:, 4:8] >> 6) << 4),
            ],
            axis=1,
        ).astype(mx.float32)
        return d * sub_scales, -(dmin * sub_mins)

    @staticmethod
    def _split_nibble_chunks(nibble_bytes: mx.array) -> mx.array:
        """Split 128 nibble bytes into (n, 8, 32) codes; chunk ``j`` of 32
        bytes carries group ``2j`` low and group ``2j+1`` high."""
        n_blocks = nibble_bytes.shape[0]
        chunks = nibble_bytes.reshape(n_blocks, 4, 32)
        return GGUFMLXQuantizedTensor._split_nibbles(chunks).reshape(n_blocks, 8, 32)

    @staticmethod
    def _pack_codes_le(codes: mx.array, bits: int) -> mx.array:
        """Pack per-row integer codes into MLX's packed ``uint32`` layout.

        Element ``i`` occupies flat bits ``[i*bits, (i+1)*bits)``,
        little-endian. For 8- and 4-bit codes that layout is just the packed
        bytes read as ``uint32``; otherwise 32 codes fill exactly ``bits``
        words and codes straddle word boundaries.
        """
        rows = codes.shape[0]
        if bits == 8:
            return codes.view(mx.uint32)
        if bits == 4:
            return (codes[:, 0::2] | (codes[:, 1::2] << 4)).view(mx.uint32)
        # uint32 shifts drop the overflowing high bits, which are OR'd into the
        # next word separately.
        grouped = codes.reshape(rows, -1, 32).astype(mx.uint32)
        words = [mx.zeros(grouped.shape[:2], mx.uint32) for _ in range(bits)]
        for position in range(32):
            word, shift = divmod(position * bits, 32)
            code = grouped[:, :, position]
            words[word] = words[word] | (code << shift)
            if shift + bits > 32:
                words[word + 1] = words[word + 1] | (code >> (32 - shift))
        return mx.stack(words, axis=-1).reshape(rows, -1)

    @property
    def bits(self) -> int:
        return _BITS[self.qweight_type]

    def compact_q4_k(self) -> GGUFMLXQuantizedTensor:
        """Share one FP32 affine pair per 128 codes when every quartet agrees."""
        if (
            self.qweight_type != GGMLQuantizationType.Q4_K
            or self.group_size != _GROUP_SIZE
            or self.in_features % 128
        ):
            return self

        def repeated(values: mx.array) -> mx.array:
            # Match the bits, including the sign of zero.
            words = values.view(mx.uint32).reshape(-1, 4)
            return mx.all(words == words[..., :1])

        if not mx.logical_and(repeated(self.scales), repeated(self.biases)).item():
            return self
        # Copy the columns so the strided views can release the original arrays.
        scales = mx.contiguous(self.scales[:, ::4])
        biases = mx.contiguous(self.biases[:, ::4])
        mx.eval(scales, biases)
        return GGUFMLXQuantizedTensor(
            self.qweight, scales, biases, self.qweight_type, group_size=128
        )

    @property
    def out_features(self) -> int:
        return self.qweight.shape[0]

    @property
    def in_features(self) -> int:
        return self.scales.shape[1] * self.group_size

    @property
    def logical_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def packed_shape(self) -> tuple[int, ...]:
        return tuple(self.qweight.shape)

    def matmul(self, x: mx.array) -> mx.array:
        """Compute ``x @ dequantize(self).T`` without materializing the weight.

        ``x`` may be float16, bfloat16, or float32, and its last dim must be
        :attr:`in_features`; any leading shape is preserved. The result has the
        same dtype as ``x`` (``mx.quantized_matmul`` may promote ``x`` against
        the stored scales to float32, so it is cast back).
        """
        out = mx.quantized_matmul(
            x,
            self.qweight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=_QUANT_MODE,
        )
        return out.astype(x.dtype)

    def gather_matmul(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        num_experts: int,
        sorted_indices: bool = False,
    ) -> mx.array:
        """Compute x @ dequantize(W_e).T for each expert e that indices selects.
        Treats this tensor as a stack of experts.

        ``sorted_indices`` may allow for a faster implementation if passed indices
        are sorted.

        ``x`` may be float16, bfloat16, or float32. ``indices`` may be any integer
        dtype and is not bounds-checked. ``sorted_indices`` is passed through to
        ``gather_qmm``, which trusts it. The result has the same dtype as ``x``
        (``mx.gather_qmm`` may promote ``x`` against the stored scales to float32,
        so it is cast back).

        See ``GGUFTensor.gather_matmul`` for what input and output shapes are used in
        a MoE forward pass.
        """

        def by_expert(array: mx.array) -> mx.array:
            return array.reshape(num_experts, -1, array.shape[-1])

        out = mx.gather_qmm(
            x,
            by_expert(self.qweight),
            scales=by_expert(self.scales),
            biases=by_expert(self.biases),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=_QUANT_MODE,
            sorted_indices=sorted_indices,
        )
        return out.astype(x.dtype)

    def embedding(self, ids: mx.array, output_dtype: mx.Dtype) -> mx.array:
        """Gather and dequantize embedding rows for ``ids``.

        Only the selected rows are dequantized; the table stays quantized. ``ids``
        of any rank >= 1 are accepted and a trailing :attr:`in_features` axis is
        appended. Ids must be in range; out-of-range ids gather garbage rows (MLX
        gather has no bounds check), so callers own that validation.
        """
        rows = mx.dequantize(
            self.qweight[ids],
            self.scales[ids],
            self.biases[ids],
            group_size=self.group_size,
            bits=self.bits,
            mode=_QUANT_MODE,
        )
        return rows.astype(output_dtype)

    def permute_rows(self, index: mx.array) -> GGUFMLXQuantizedTensor:
        """Return a copy with output rows reordered by ``index`` (load-time).

        ``index`` must be a permutation of ``range(out_features)``. The packed
        ``qweight`` and its affine ``scales``/``biases`` all carry output rows
        on axis 0 and quantize along the (untouched) input axis, so gathering
        the three together stays bit-exact to a dequantize-permute-requantize
        and keeps the tensor MLX-native quantized. Used to undo llama.cpp's
        stored row order at load time.
        """
        out_features = self.out_features
        if index.ndim != 1 or index.shape[0] != out_features:
            raise ValueError(
                f"permute_rows index must be 1-D of length {out_features} "
                f"(out_features), got shape {tuple(index.shape)}"
            )
        ordered = mx.sort(index)
        if not bool(mx.all(ordered == mx.arange(out_features)).item()):
            raise ValueError(
                "permute_rows index must be a permutation of "
                f"range({out_features}); got duplicate or out-of-range values"
            )
        return GGUFMLXQuantizedTensor(
            qweight=self.qweight[index],
            scales=self.scales[index],
            biases=self.biases[index],
            qweight_type=self.qweight_type,
            group_size=self.group_size,
        )

    def eval_arrays(self) -> None:
        """Materialize the packed arrays backing this quantized tensor."""
        mx.eval(self.qweight, self.scales, self.biases)
