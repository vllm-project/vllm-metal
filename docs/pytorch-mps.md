# PyTorch MPS decision contract

The opt-in MPS path should reuse upstream model and serving logic. Local code
should provide device integration and measured kernel improvements.

## Try the backend

Use the [normal installation](installation.md), then select MPS.
Always set `PYTORCH_ENABLE_MPS_FALLBACK=0` for MPS runs to disable PyTorch's optional CPU fallback.

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
  vllm serve Qwen/Qwen3-0.6B --dtype bfloat16
```

Release wheels include both native launchers and the shared Metal shaders;
no compiler is needed. Source checkouts use the [development setup](CONTRIBUTING.md#development-setup).
Use FP16/BF16 checkpoints, or dense FP8 models with per-tensor or per-channel
scaling (`fp8`, `modelopt`, `compressed-tensors`, or online `--quantization
fp8_per_tensor` / `fp8_per_channel`).
MoE models with softmax top-k routing and bias-free SwiGLU experts can use
packed `compressed-tensors` W4A16 weights. The shared Metal kernels read the
INT4 codes directly with symmetric scales per group of 32, 64 or 128 weights.
Only routed experts can be packed. Use FP16 or BF16 for the rest of the model.
Unquantized SiLU experts use PyTorch operations and decode more slowly than on MLX.
The KV cache is split across Metal buffers at layer boundaries, so an explicit
`--kv-cache-memory-bytes` may exceed one Metal buffer's limit when it fits the
working set. One layer's full cache must still fit in a single buffer; startup
reports the layer and size otherwise.

Automatic KV sizing runs the model warmup before allocating the serving cache.
It measures peak live tensor memory during a single prefill of up to 64 tokens
with attention on a temporary cache. The worker scales this peak to the largest
scheduled batch. It also measures logits and their FP32 sampling copy at the
configured sampling concurrency.
It reserves the larger allowance plus 512 MiB of headroom for allocator and
driver overhead. Larger batches can use different kernels, and Metal heaps can
grow in large increments, so the budget is a target rather than a hard limit.
An explicit `--kv-cache-memory-bytes` skips profiling and keeps the usual
post-allocation warmup.

Greedy decoding and seeded sampling with temperature, top-k, top-p, min-p,
`allowed_token_ids`, `logit_bias`, `min_tokens`, `repetition_penalty`,
`frequency_penalty`, and `presence_penalty` are supported. Structured outputs
(JSON schema, regex, and choice) are supported. Output-token and prompt logprobs
are supported; explicit token-ID scoring is not yet supported.

For speech and image generation and duplex conversations, see [Omni](omni.md).

## EAGLE3 speculative decoding

Use a matching EAGLE3 draft with a dense FP16/BF16 text target and greedy requests:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
  vllm serve Qwen/Qwen3-8B --dtype bfloat16 \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"use_local_argmax_reduction":true}'
```

Output logprobs and structured outputs are supported. Parallel drafting,
probabilistic sampling, and hybrid recurrent targets are not supported. Measure
draft length on your workload; more draft tokens do not always improve throughput.

## Speech-to-text (Whisper and Qwen3-ASR)

Set `VLLM_METAL_BACKEND=mps` to serve speech-to-text models.
See [STT](stt.md) for commands and endpoint options.

## Models

- Use `model_impl="auto"` and vLLM's resolver. Keep model definitions and weight
  loading upstream; do not select a model implementation by its directory name.
- Follow the [hardware-agnostic model direction](https://pytorch.org/blog/hardware-agnostic-models-in-vllm/),
  but do not force `model_impl="transformers"`. In vLLM 0.30, that backend rejects
  layers outside the Transformers attention interface, including Qwen3.5's GDN
  layers. Use its upstream native definition and add MPS state/operator support.
  Revisit this choice as upstream hardware-agnostic coverage grows.
- Extend upstream scheduler, cache, speculative-decoding and omni contracts.
  Continuous batching and duplex are requirements for the corresponding serving
  features, not optional follow-ups to a single-request implementation.

Qwen3.5 Gated DeltaNet uses the shared Metal recurrence for packed decode and
prefill in one launch through `torch.mps.load_metallib`, like RoPE and RMSNorm,
with unexpanded Q/K heads. Its FP32 state uses upstream
`MambaSpec`'s `[slots, value_heads, value_dim, key_dim]` layout and physical page
stride directly. Fresh sequences initialize their state inside the kernel;
resumed sequences keep it, and PAD/empty rows leave state and output untouched.
Normalization, log-gate conversion to decay, and recurrence remain FP32. The
kernel writes output directly in the model dtype without an FP32 output scratch
or copy back.

Single-token decode runs the depthwise convolution and SiLU in one dispatch
of the decode kernel MLX also uses. It reads the paged history in place in any
conv cache dtype, rounds the convolution to the model dtype, applies SiLU in
FP32, and shifts the newest input into the history. PAD rows leave history and
output untouched. Prefill convolution uses upstream Torch.

## Adding Omni models

- Keep model definitions, weight loading, audio processing, and cache algorithms
  in vllm-omni. Reuse its worker and runner interfaces through `omni.py`.
- Put MPS deployment defaults in `pytorch_backend/deploy/`; keep
  `omni_platform.py` limited to platform capabilities.
- Put model-family operator registrations in `pytorch_backend/models/`.
  Follow `qwen3_code_predictor.py`: a small `install()` function, upstream
  `register_oot` hooks, and shared MPS operations. Register before model loading.
- Add a shared helper only when another model needs the same behavior. Validate
  matching-checkpoint parity and real serving at batch sizes 1, 4, and 8.

## Kernels: choose the existing integration point

Choose the implementation and its upstream hook separately. Plain RMSNorm reuses
PyTorch's fused operation through a vLLM IR registration. Residual-add RMSNorm
uses a bundled Metal kernel for contiguous two-dimensional FP16/BF16 inputs and
one-dimensional weights; other supported layouts retain the PyTorch path. The
kernel computes variance from the FP32 residual sum, then rounds the normalized
value before applying the learned weight, preserving vLLM's numerical contract.

| What needs changing? | Use |
| --- | --- |
| PyTorch already implements the operation on MPS | Call that operation, including its fused form. |
| A vLLM IR operator needs an MPS implementation | Register an IR implementation. |
| An existing `CustomOp` needs a different forward implementation | Use `register_oot`; retain the upstream layer and weight loading. |
| Attention metadata, recurrent state, expert execution or quantized weights need device support | Use the corresponding upstream backend interface or `PluggableLayer` hook. An operator registration alone does not supply these contracts. |
| An operation has no suitable implementation | Reuse a shared Metal kernel first; otherwise write a small TileLang kernel behind the same hook. |

- Profile before adding kernels. For fusion across operations, evaluate PyTorch
  compilation; registering an operator does not fuse its callers automatically.
- If upstream has no suitable hook, contribute one. Keep necessary temporary
  adapters narrow and version-specific; avoid copying algorithms or model blocks.
- Reject configurations for concrete missing behavior or incompatible kernel
  contracts. Keep unverified models blank in the support matrix, not in a runtime
  model allowlist. Preserve upstream numerical, cache-lifetime and mutation semantics.
