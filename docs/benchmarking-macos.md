# Benchmarking on macOS

Use a real `vllm serve` process for serving performance claims, with the
same workload and configuration in each comparison. Kernel timing, offline
generation and HTTP serving answer different questions; report them separately.
The measurements in [#713](https://github.com/vllm-project/vllm-metal/issues/713)
illustrate how process topology, desktop GPU activity and short probes can
distort both absolute numbers and speedup ratios.

## Start with a serving workload

Activate the [project environment](installation.md). For source changes,
follow the [native build instructions](CONTRIBUTING.md#editing-the-metal-kernels)
and restart the server so it loads the tested Python code and native artifacts.

This example measures one request at a time with a local checkpoint. Choose
lengths that fit the model and available KV cache; 8K is an example workload,
not a guarantee that a particular attention optimization is eligible.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve /path/to/model \
  --host 127.0.0.1 --port 8000 --served-model-name bench \
  --max-model-len 9216 --max-num-seqs 1 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --generation-config vllm
```

From another terminal in the same environment:

```bash
vllm bench serve --model /path/to/model --served-model-name bench \
  --backend openai --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --dataset-name random --random-input-len 8192 --random-output-len 128 \
  --random-range-ratio 0 --num-prompts 8 --num-warmups 2 \
  --request-rate inf --max-concurrency 1 --ignore-eos --temperature 0 --seed 713 \
  --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir benchmark-results
```

Use [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/) for
other workloads. Increase both the server's sequence limit and the client's
concurrency for concurrent serving. Client concurrency does not establish the
number of decode rows in an actual scheduler step. Synthetic prompts help
control workload size; use representative prompts as well when content affects
the work, particularly speculative acceptance or MoE routing.

With `--ignore-eos` and one output length, concurrent closed-loop requests
that start together finish on the same decode step, and their replacements
then arrive and prefill together, which inflates target-only TTFT.
Speculative decoding staggers requests because accepted lengths differ, so the
two arms run under different arrival patterns. For concurrent comparisons, vary
the output length with the same seed in each arm, for example
`--random-range-ratio '{"input": 0, "output": 0.5}'` with the random dataset,
or per-prompt `output_tokens` with `--dataset-name custom --custom-output-len -1`.
Otherwise state the fixed length next to any TTFT result.

Setting `VLLM_ENABLE_V1_MULTIPROCESSING=0` changes the engine process topology
and can change CPU/GPU overlap and throughput. `LLM(...)` does not itself imply
that this setting is off. Offline measurements remain useful when labeled with
their actual topology, but their absolute rates or A/B ratios should not be
substituted for serving results.

## Measure short requests during a long prefill

Set `--max-num-seqs` to at least 2 and allow two in-flight requests in the
client. If you set `--max-num-active-seqs`, keep it at least 2 as well. In an
otherwise idle server, sample `vllm:num_requests_running` on `/metrics` to
check that both requests were admitted concurrently.

Measure each request alone, then send the same short request at a fixed
offset during a multi-chunk long prefill. Record the actual send offset
relative to the long request and report both first-token latencies.

Compare `--long-prefill-token-threshold` values at a fixed batch capacity
and scheduling budget. vLLM can waive the cap for a lone prefill. To
test shorter solo chunks, vary `--max-num-scheduled-tokens` separately
and keep `--max-num-batched-tokens` fixed. Report the cost to cold solo
prefill alongside any improvement in late-peer latency.

Keep sampling and async scheduling fixed across arms. Compare cold runs
separately from warmed runs, and match cached and fresh input token counts
between arms. Use client timestamps to check whether the short stream
started before the long stream's first token. In a separate diagnostic run,
`--enable-logging-iteration-details` reports aggregate scheduled context
and generation work. Use a scoped Metal trace when attributing that time
to GPU execution.

## Control warmup and machine state

- Warm every comparison arm with the real workload. Exclude model loading,
  compilation and discarded warmup requests from steady-state timings; measure
  cold start separately if it matters. The two warmup requests above are a
  starting point, not proof that clocks, caches and timings have stabilized.
- Repeat A/B runs in alternating or randomized order. Keep power source and
  power mode consistent; record background GPU activity before and between
  measurement windows, along with observations during the workload.
- WindowServer, browsers and other applications can use the GPU even when
  vLLM is idle. For isolated measurements, reduce competing activity. To study
  desktop contention, keep that load controlled and label the results.
- A short GEMM probe also measures clock ramp-up, launch overhead and its
  particular matrix shape. Prefer sustained real inference when assessing
  performance. A longer probe (for example, 30 seconds) is a diagnostic aid,
  not a universal GPU-health test or a replacement for the serving workload.

Useful read-only observations on macOS:

```bash
pmset -g batt
pmset -g custom
pmset -g therm
ioreg -r -c AGXAccelerator -d 1 | grep -oE '"Device Utilization %"=[0-9]+'
```

Sample repeatedly rather than relying on one reading. IORegistry counters vary
by device and macOS version; missing output means unavailable, not zero usage.
The utilization counter is device-wide: during inference it includes the
benchmark itself and cannot attribute usage to a competing process. There is
no universal utilization cutoff that certifies a clean comparison. Likewise,
no thermal warning does not prove stable GPU clocks. Record memory pressure
and swapping if the workload approaches available unified memory.

## Compare the same work and verify the route

Keep model weights and quantization, tokenizer, input token IDs, output length,
sampling settings, cache dtype, context limits, prefill chunk size and
concurrency fixed. Record actual input/output token counts and the timed KV
length range; requested lengths alone may not describe the executed workload.
Disable prefix caching for uncached comparisons, as above, or deliberately
control the cached prefixes in both arms.

For a GQA decode comparison, run the same workload with the default routing
and with `VLLM_METAL_DISABLE_GQA_DECODE=1`. Restart the server and its workers
between runs. Short contexts can take the same path in both runs.

To verify the route in an idle worker, get `ops` from `vllm_metal.metal.get_ops()`
and save the previous setting returned by `ops._set_paged_dispatch_diagnostics(True)`.
Evaluate one attention call. For pure decode, `ops.last_paged_dispatch()` reports
`gqa_decode` when the producer ran. For a mixed batch, `ops.last_gqa_num_requests()`
counts the decode rows that used GQA. Restore the previous setting after the check.
Run these diagnostics and [GPU captures](profiling.md) separately from timing.

Numerical attention tests, actual dispatch and serving speed are separate
evidence. Natural generations can diverge even with greedy sampling; for
content-sensitive comparisons, use a controlled token history and label that
protocol. Neither close attention outputs nor matching throughput establishes
model-quality equivalence.

## Interpret and report the result

| Metric | What it measures |
| --- | --- |
| TTFT | Client time to the first generated token, including queueing and prefill. HTTP response headers alone are not that token. |
| TPOT / inter-token latency | Generation timing after the first token; retain the tool's definition and report the distribution. |
| Output throughput | Completed output tokens divided by the benchmark duration, including the workload's prefill and queueing. It is not a decode-only rate. |
| Kernel time | The measured attention operation, excluding the rest of the model and serving stack. |

A custom streaming client must count returned token IDs or completion usage,
not SSE chunks, characters or words. Chunks can contain multiple tokens. For
a per-request decode-only rate, use token counts and timestamps from the same
window, excluding tokens already received in its first event; retain the
chunking details rather than treating each event as one token.

Report repeated measurements with spread and paired comparisons where possible,
not just the fastest run. Preserve near-flat, noisy and order-sensitive results;
do not assume a small loss is thermal noise without evidence. Save detailed
results and server logs with:

- Hardware (chip, GPU cores, RAM), macOS, power mode and observed competing load.
- vLLM, vllm-metal and MLX versions; source revision and build mode for local code.
- Model/checkpoint identity, relevant settings, commands, actual token lengths,
  warmup procedure, repetitions and ordering.
- Executed routes, successful/failed request counts, latency distributions and
  the definition of each reported speedup.

Attach only the scope, final results and material limitations to the PR;
link the detailed records so others can reproduce the comparison.
