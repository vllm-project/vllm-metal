#include <metal_stdlib>
using namespace metal;

// PyTorch-MPS entry point of the scan in recurrent_scan.metal.
// torch.mps.load_metallib cannot set function constants, so all sizes are
// arguments.
template <typename T, typename S, typename O>
[[kernel]] void gdn_linear_attention(
    const device T *__restrict__ q          [[buffer(0)]],
    const device T *__restrict__ k          [[buffer(1)]],
    const device T *__restrict__ v          [[buffer(2)]],
    const device T *__restrict__ g          [[buffer(3)]],
    const device T *__restrict__ beta       [[buffer(4)]],
    device S *__restrict__ state_pool       [[buffer(5)]],
    const device int *__restrict__ cu_seqlens    [[buffer(6)]],
    const device int *__restrict__ slot_mapping  [[buffer(7)]],
    device O *__restrict__ y                [[buffer(8)]],
    constant int &num_requests              [[buffer(9)]],
    constant int &Hk                        [[buffer(10)]],
    constant int &Hv                        [[buffer(11)]],
    constant int &Dk                        [[buffer(12)]],
    constant int &Dv                        [[buffer(13)]],
    constant int64_t &state_stride [[buffer(14)]],
    const device bool *has_initial_state    [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_simdgroup]])
{
    const int req_idx = gid.z / Hv;
    const int hv_idx = gid.z % Hv;
    const int dv_idx = gid.x;

    if (req_idx >= num_requests || dv_idx >= Dv) return;

    // Map value head -> key head (GQA-style grouping)
    const int hk_idx = hv_idx / (Hv / Hk);

    // Sequence boundaries for this request
    const int seq_start = cu_seqlens[req_idx];
    const int seq_end = cu_seqlens[req_idx + 1];
    const int seq_len = seq_end - seq_start;

    // State pool slot for this request: [max_seqs, Hv, Dv, Dk]
    const int slot = slot_mapping[req_idx];
    // PAD requests own neither output nor state. Do not form a negative pointer.
    if (slot < 0 || seq_len == 0) return;
    device S *state_ptr = state_pool
        + int64_t(slot) * state_stride + (hv_idx * Dv + dv_idx) * Dk;

    const int lane_values = Dk / 32;
    const int key_start = (seq_start * Hk + hk_idx) * Dk + tid * lane_values;
    const int head_start = seq_start * Hv + hv_idx;
    const int value_start = head_start * Dv + dv_idx;
    state_ptr += tid * lane_values;
    scan_lane<false>(
        q + key_start, k + key_start, v + value_start, g + head_start,
        beta + head_start, state_ptr, state_ptr, y + value_start, seq_len,
        lane_values, Hk * Dk, Hv * Dv, Hv, /*vector_gate=*/false,
        has_initial_state[req_idx], /*writes_output=*/tid == 0,
        /*read_back=*/true, /*has_skip=*/false, /*skip=*/0.0f);
}

// Template instantiations — same pattern as reshape_and_cache.metal
#define instantiate_gdn(type, state_type, out_type, suffix) \
  template [[host_name("gdn_linear_attention_" #type suffix)]]     \
  [[kernel]] void gdn_linear_attention<type, state_type, out_type>( \
      const device type*, const device type*,                      \
      const device type*, const device type*,                      \
      const device type*, device state_type*,                      \
      const device int*, const device int*,                        \
      device out_type*,                                            \
      constant int&, constant int&, constant int&,                 \
      constant int&, constant int&,                                \
      constant int64_t&, const device bool*, uint3, uint);

instantiate_gdn(float, float, float, "_initial");
instantiate_gdn(half, float, half, "_state_float_initial");
instantiate_gdn(bfloat16_t, float, bfloat16_t, "_state_float_initial");
instantiate_gdn(float, float, half, "_out_half_initial");
instantiate_gdn(float, float, bfloat16_t, "_out_bfloat16_t_initial");
#undef instantiate_gdn
