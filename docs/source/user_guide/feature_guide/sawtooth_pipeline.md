# Layered pipeline parallelism

Layered PP (also called sawtooth PP) interleaves contiguous layer groups on
physical ranks. With two ranks and four logical groups, one batch travels
through G0 on rank 0, G1 on rank 1, G2 on rank 0 and G3 on rank 1.
This lets each rank execute some of the full-context and some of the
tail-window computation in a DeepSeek V4.1 prefill.

## Enable the experimental path

Use the unmodified vLLM checkout pinned by `.github/vllm-main-verified.commit`
and the Ascend V2 runner. Set `--pipeline-parallel-size 2` and add
`"sawtooth_pipeline": {"enabled": true}` to `--additional-config`.
Omit the key to use the upstream scheduler and native PP transport.
Explicit policy objects replace the shorthand defaults. The scheduler checks
the topology and rejects unsupported combinations before serving.

The layer plan uses global, half-open intervals. Only the first group
performs input embedding and only the last group samples. A request retains
its slot generation until all ranks acknowledge the round. Token and KV
ownership are settled once per logical step, including rejected drafts and
cancelled requests. Each edge owns its send and receive buffers until its
communication and consumer fences complete. The return edge is posted early
on a separate HCCL stream via the PPTransport interface.

For DSpark the model captures the residual **entering** a requested layer.
An index equal to a group end belongs to the following group. Each edge
carries the auxiliary states already captured, in global order. For example,
layers 37, 38 and 39 all fall in G3 for boundaries 0, 10, 20, 32, 40.
The draft graph setting follows the speculative configuration.

## Decode graph sizes

Decode admission uses captured request capacities and the verification width.
Padding never creates scheduler requests or advances an extra token. A padded
single-batch split is mutually exclusive with native staggering and requires
non-speculative decode. Mixed batches, unsupported shapes and requests with
pending dependencies remain subject to normal eligibility and KV checks.

## Context parallelism and scheduling

For PP2 with TP1 and DP1, PCP4 and PCP8 use rank-local activation sizes.
The scheduler can balance adjacent prefill chunks and plan a decode partner
at the phase boundary. It cannot move a request ahead of its previous
sample. The implementation keeps graph admission separate from chunk
selection. The optional fused preparation paths have per-operation guards.

Review the [runtime settings](../../developer_guide/sawtooth_runtime_config.md)
and the A5 DSpark example in `examples/sawtooth` before enabling these
options. Validate the model, graph buckets and topology on the target NPUs.
