// SPDX-License-Identifier: Apache-2.0
//
// Head-tiled simdgroup_matrix (8x8 MMA) sparse attention over QSA-selected
// key groups on paged K/V. Each threadgroup serves one query row and up to
// BLOCK_H=8 query heads sharing one KV head across D_SPLIT=4 SIMD groups.
//
// Template params: T, D_SIZE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_FACTOR, GROUP,
//   BLOCK_SIZE, TOPK_GROUPS, TILE_KV
// Grid: (128, rows, NUM_KV_HEADS * ceil(GQA_FACTOR / 8))

constexpr int BLOCK_H = 8;
constexpr int D_SPLIT = 4;
constexpr int NUM_THREADS = D_SPLIT * 32;
constexpr int TD_O = D_SIZE / (D_SPLIT * 8);
constexpr int TK = TILE_KV / 8;
constexpr int ROWS_PER_SG = TILE_KV / D_SPLIT;
constexpr int LD = D_SIZE + 8;
using vecLoadT = metal::conditional_t<
    D_SIZE >= 256, uint4, metal::conditional_t<D_SIZE >= 128, uint2, uint>>;
constexpr int VEC = int(sizeof(vecLoadT) / sizeof(T));
using vec2T = vec<T, 2>;
using vec2F = vec<float, 2>;

static_assert(D_SIZE % (D_SPLIT * 8) == 0, "D_SIZE must divide D_SPLIT * 8");
static_assert(TILE_KV % 8 == 0 && TILE_KV % D_SPLIT == 0, "TILE_KV must divide 8 and D_SPLIT");
static_assert(LD % VEC == 0 && D_SIZE % VEC == 0, "KV stride must satisfy vector alignment");
static_assert(2 * TILE_KV * sizeof(T) >= BLOCK_H * sizeof(float), "O_smem must fit in KV_smem");

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;
const int d_base = int(sg) * TD_O;

constexpr int blocks_per_kv = (GQA_FACTOR + BLOCK_H - 1) / BLOCK_H;
const int row = int(threadgroup_position_in_grid.y);
const int tile_in_row = int(threadgroup_position_in_grid.z);
const int kv_head_idx = tile_in_row / blocks_per_kv;
const int local_h_base = (tile_in_row % blocks_per_kv) * BLOCK_H;
const int q_head_base = kv_head_idx * GQA_FACTOR + local_h_base;
const int valid_h = min(BLOCK_H, GQA_FACTOR - local_h_base);

const int query_end = int(query_ends[row]);
auto table = block_tables + int64_t(row_requests[row]) * block_tables_strides[0];
auto row_groups = selected_groups + int64_t(row) * TOPK_GROUPS;
const int64_t k_head = int64_t(kv_head_idx) * k_cache_strides[2];
const int64_t v_head = int64_t(kv_head_idx) * v_cache_strides[2];

alignas(vecLoadT) threadgroup T KV_smem[2 * TILE_KV * LD];
threadgroup T* K_smem = KV_smem;
threadgroup T* V_smem = KV_smem + TILE_KV * LD;
threadgroup vec2F S_xchg[D_SPLIT * TK * 32];
threadgroup uchar valid_slot[TILE_KV];

// Stage Q[BLOCK_H, D_SIZE] into K_smem, then load each SIMD group's D slice.
auto q_base = queries + (int64_t(row) * NUM_Q_HEADS + q_head_base) * D_SIZE;
for (int i = int(tid); i < BLOCK_H * D_SIZE; i += NUM_THREADS) {
  int h = i / D_SIZE, d = i % D_SIZE;
  K_smem[h * LD + d] = (h < valid_h) ? q_base[h * D_SIZE + d] : T(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

vec2T Qreg[TD_O];
#pragma unroll
for (int dd = 0; dd < TD_O; ++dd) {
  simdgroup_matrix<T, 8, 8> tmp;
  simdgroup_load(tmp, K_smem + (d_base + dd) * 8, LD);
  Qreg[dd] = reinterpret_cast<thread vec2T&>(tmp.thread_elements());
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Column coordinate of this lane's 2 elements inside an 8x8 MMA fragment.
const int fn = ((int(lane) >> 3) & 1) * 4 + (int(lane) & 1) * 2;
float max_score = -INFINITY;
float sum_score = 0.0f;
vec2F Oreg[TD_O];
#pragma unroll
for (int dd = 0; dd < TD_O; ++dd) Oreg[dd] = vec2F(0.0f);

constexpr int selected_length = TOPK_GROUPS * GROUP;
const int tail = query_end % GROUP;
const int start_tile = max(TOPK_GROUPS - query_end / GROUP, 0) * GROUP / TILE_KV;
const int total_tiles = (selected_length + tail + TILE_KV - 1) / TILE_KV;

for (int tile = start_tile; tile < total_tiles; ++tile) {
  const int slot_base = tile * TILE_KV;
  const vecLoadT zero = {};
  int cached_gs = -1, cached_grp = -1, cached_blk = -1;
  int64_t cached_page = -1;

  #pragma unroll
  for (int ti = 0; ti < ROWS_PER_SG; ++ti) {
    int t = int(sg) * ROWS_PER_SG + ti;
    int slot = slot_base + t;
    int pos = -1;
    if (slot < selected_length) {
      int gs = slot / GROUP;
      if (gs != cached_gs) {
        cached_gs = gs;
        cached_grp = int(row_groups[gs]);
      }
      if (cached_grp >= 0) {
        int cand = cached_grp * GROUP + (slot % GROUP);
        if (cand < query_end) pos = cand;
      }
    } else if (slot - selected_length < tail) {
      pos = query_end - tail + (slot - selected_length);
    }
    if (lane == 0) valid_slot[t] = (pos >= 0) ? 1 : 0;

    if (pos >= 0) {
      int blk = pos / BLOCK_SIZE;
      if (blk != cached_blk) {
        cached_blk = blk;
        cached_page = int64_t(table[blk]);
      }
      int64_t tok = int64_t(pos % BLOCK_SIZE);
      auto kptr = k_cache + cached_page * k_cache_strides[0] + tok * k_cache_strides[1] + k_head;
      auto vptr = v_cache + cached_page * v_cache_strides[0] + tok * v_cache_strides[1] + v_head;
      // Indexer padding can misalign a physical page. All lanes share the row.
      if (__builtin_is_aligned(kptr, alignof(vecLoadT)) &&
          __builtin_is_aligned(vptr, alignof(vecLoadT))) {
        #pragma unroll
        for (int d = int(lane) * VEC; d < D_SIZE; d += 32 * VEC) {
          qsa_load_vec<vecLoadT>(&K_smem[t * LD + d], kptr + d);
          qsa_load_vec<vecLoadT>(&V_smem[t * LD + d], vptr + d);
        }
      } else {
        #pragma unroll
        for (int d = int(lane); d < D_SIZE; d += 32) {
          K_smem[t * LD + d] = kptr[d];
          V_smem[t * LD + d] = vptr[d];
        }
      }
    } else {
      #pragma unroll
      for (int d = int(lane) * VEC; d < D_SIZE; d += 32 * VEC) {
        *reinterpret_cast<threadgroup vecLoadT*>(&K_smem[t * LD + d]) = zero;
        *reinterpret_cast<threadgroup vecLoadT*>(&V_smem[t * LD + d]) = zero;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // QK^T partial MMA over this SIMD group's D slice, then sum across D_SPLIT.
  vec2F Sreg[TK];
  #pragma unroll
  for (int k = 0; k < TK; ++k) Sreg[k] = vec2F(0.0f);
  #pragma unroll
  for (int dd = 0; dd < TD_O; ++dd) {
    simdgroup_matrix<T, 8, 8> q_frag;
    reinterpret_cast<thread vec2T&>(q_frag.thread_elements()) = Qreg[dd];
    #pragma unroll
    for (int k = 0; k < TK; ++k) {
      simdgroup_matrix<T, 8, 8> k_frag;
      simdgroup_load(k_frag, K_smem + k * 8 * LD + (d_base + dd) * 8, LD, ulong2(0), true);
      simdgroup_matrix<float, 8, 8> s_frag;
      reinterpret_cast<thread vec2F&>(s_frag.thread_elements()) = Sreg[k];
      simdgroup_multiply_accumulate(s_frag, q_frag, k_frag, s_frag);
      Sreg[k] = reinterpret_cast<thread vec2F&>(s_frag.thread_elements());
    }
  }

  #pragma unroll
  for (int k = 0; k < TK; ++k) S_xchg[(int(sg) * TK + k) * 32 + int(lane)] = Sreg[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    vec2F acc = S_xchg[k * 32 + int(lane)];
    #pragma unroll
    for (int p = 1; p < D_SPLIT; ++p) acc += S_xchg[(p * TK + k) * 32 + int(lane)];
    Sreg[k] = acc;
  }

  // Convert differences to base two only after subtracting the maximum.
  // Each row spans four lanes differing in bits {0, 3}.
  float row_max = -INFINITY;
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    #pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float s = valid_slot[k * 8 + fn + jj] ? (Sreg[k][jj] * scale[0]) : -INFINITY;
      Sreg[k][jj] = s;
      row_max = max(row_max, s);
    }
  }
  row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
  row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));
  float new_max = max(max_score, row_max);
  float factor = (new_max > max_score)
                     ? ((max_score == -INFINITY) ? 0.0f : fast::exp2((max_score - new_max) * M_LOG2E_F))
                     : 1.0f;
  max_score = new_max;

  float row_sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    #pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float p = (Sreg[k][jj] == -INFINITY) ? 0.0f : fast::exp2((Sreg[k][jj] - new_max) * M_LOG2E_F);
      Sreg[k][jj] = p;
      row_sum += p;
    }
  }
  row_sum += simd_shuffle_xor(row_sum, ushort(1));
  row_sum += simd_shuffle_xor(row_sum, ushort(8));
  sum_score = sum_score * factor + row_sum;
  #pragma unroll
  for (int dd = 0; dd < TD_O; ++dd) Oreg[dd] *= factor;

  // PV accumulation (FP32 P x T V -> FP32 O).
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    simdgroup_matrix<float, 8, 8> p_frag;
    reinterpret_cast<thread vec2F&>(p_frag.thread_elements()) = Sreg[k];
    #pragma unroll
    for (int dd = 0; dd < TD_O; ++dd) {
      simdgroup_matrix<T, 8, 8> v_frag;
      simdgroup_load(v_frag, V_smem + k * 8 * LD + (d_base + dd) * 8, LD);
      simdgroup_matrix<float, 8, 8> o_frag;
      reinterpret_cast<thread vec2F&>(o_frag.thread_elements()) = Oreg[dd];
      simdgroup_multiply_accumulate(o_frag, p_frag, v_frag, o_frag);
      Oreg[dd] = reinterpret_cast<thread vec2F&>(o_frag.thread_elements());
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Normalize and write out via KV_smem reused as FP32 O_smem.
float inv_sum = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
threadgroup float* O_smem = reinterpret_cast<threadgroup float*>(KV_smem);
#pragma unroll
for (int dd = 0; dd < TD_O; ++dd) {
  simdgroup_matrix<float, 8, 8> o_frag;
  reinterpret_cast<thread vec2F&>(o_frag.thread_elements()) = Oreg[dd] * inv_sum;
  simdgroup_store(o_frag, O_smem + (d_base + dd) * 8, LD);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

device T* out_base = out + (int64_t(row) * NUM_Q_HEADS + q_head_base) * D_SIZE;
for (int i = int(tid); i < valid_h * D_SIZE; i += NUM_THREADS) {
  int h = i / D_SIZE, d = i % D_SIZE;
  out_base[h * D_SIZE + d] = T(O_smem[h * LD + d]);
}
