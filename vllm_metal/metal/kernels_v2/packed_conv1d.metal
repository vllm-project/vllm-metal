// SPDX-License-Identifier: Apache-2.0
// First emit one output per (token, channel). The remaining threads write
// compact replacement tails, so even short chunks can safely read old state.
// Gated input is [B, C, X] per token. Round B * X to the projection dtype
// before both accumulation and storage, as in the native MLX module.
constexpr int input_width = Gated ? 3 * CONV_DIM : CONV_DIM;
uint tid = thread_position_in_grid.x;
constexpr int state_len = KERNEL_SIZE - 1;
const int64_t slot_stride = conv_state_in_strides[0];
const int64_t history_stride = conv_state_in_strides[1];
const int64_t channel_stride = conv_state_in_strides[2];
uint output_threads = (uint)total_tokens * CONV_DIM;

if (tid < output_threads) {
    const int token_idx = int(tid / CONV_DIM);
    uint c = tid % CONV_DIM;

    int req_idx = find_seq_idx(cu_seqlens, token_idx, num_requests);
    int seq_start = cu_seqlens[req_idx];
    int local_t = token_idx - seq_start;
    uint slot = (uint)slot_mapping[req_idx];
    int64_t state_base = slot * slot_stride + c * channel_stride;
    int weight_base = c * KERNEL_SIZE;

    float acc = 0.0f;
    for (int j = 0; j < KERNEL_SIZE; ++j) {
        int conv_pos = local_t + j;
        float val;
        if (conv_pos < state_len) {
            val = static_cast<float>(
                conv_state_in[state_base + conv_pos * history_stride]);
        } else {
            int input_t = seq_start + conv_pos - state_len;
            int idx = input_t * input_width + c;
            InT x = input[idx];
            if constexpr (Gated) x = InT(x * input[idx + 2 * CONV_DIM]);
            val = static_cast<float>(x);
        }
        acc += val * static_cast<float>(weights[weight_base + j]);
    }

    T conv = static_cast<T>(acc);
    if constexpr (Gated) {
        output[tid] = conv * T(input[token_idx * input_width + CONV_DIM + c]);
    } else {
        // Match nn.silu(nn.Conv1d(...)): round the convolution and sigmoid to T.
        auto sigmoid_tail = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        T sigmoid = (conv < 0) ? sigmoid_tail : 1 - sigmoid_tail;
        output[tid] = conv * sigmoid;
    }
    return;
}

uint state_tid = tid - output_threads;
uint state_linear = state_tid / CONV_DIM;
uint c = state_tid % CONV_DIM;
uint req_idx = state_linear / state_len;
uint state_pos = state_linear % state_len;
if (req_idx >= (uint)num_requests) return;

int seq_start = cu_seqlens[req_idx];
int seq_end = cu_seqlens[req_idx + 1];
int seq_len = seq_end - seq_start;
uint slot = (uint)slot_mapping[req_idx];
int64_t state_base = slot * slot_stride + c * channel_stride;
int state_out_base = (req_idx * state_len + state_pos) * CONV_DIM + c;

int conv_pos = seq_len + (int)state_pos;
if (conv_pos < state_len) {
    conv_state_out[state_out_base] =
        conv_state_in[state_base + conv_pos * history_stride];
} else {
    int input_t = seq_start + conv_pos - state_len;
    int idx = input_t * input_width + c;
    InT x = input[idx];
    if constexpr (Gated) x = InT(x * input[idx + 2 * CONV_DIM]);
    conv_state_out[state_out_base] = static_cast<StT>(x);
}
