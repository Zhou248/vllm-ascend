# Sawtooth PP on A5 with stock vLLM 0.34.0

Use the existing launch command with the same sawtooth_pipeline settings
under additional_config. Remove the old import adapter from the launcher
and restart all workers. Keep independent deployment settings such as the
Engram guard. No extra import path or second vLLM tree is needed.

## Versions

| Component | Revision |
| --- | --- |
| vLLM input | 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca |
| vLLM behavior reference | 5b5fb0591b2721d2cf87932edd26b6555dff8fb8 |
| vLLM-Ascend reference | 5894bc168cd630e31272d3ae35123e641bde1215 |

## Registration

The Ascend plugin registers platform patches for vLLM 0.34.0.
The worker registers its V2 patches through adapt_patch(). Plain Python
bindings retain existing class references. The enabled path checks the
reviewed vLLM file digests once per process and rejects version drift.

* Platform patches handle engine setup, request validation, KV capacity,
  bounded prompt hashing, scheduling and all-rank acknowledgements.
* Virtual scheduling extends the output dataclass and specializes the admission
  loop. Queue operations, preemption, release and async placeholders use native
  methods. On completion a per-request pass settles the ledger and publishes
  the verified KV frontier. Stock update_from_output handles all token counters,
  stop conditions, client responses and metrics. A scheduler-local view checks
  duplicate publications against the ledger and is restored even on exceptions.
* Worker patches handle interleaved Qwen layers, graph dispatch and sample
  transport. DeepSeek V4 and V4.1 use the Ascend layer builder directly.
  The existing DSpark patch isolates the local draft from the target plan.
* Each batch is admitted once. Only active virtual rounds use the specialized
  forward path. Native execution, capture and dummy runs use upstream
  execute_model. Dispatch resolves through the runner module to keep the
  existing Ascend graph patch active.

For ordinary PP disable sawtooth_pipeline.enabled before startup.
Restart with the original backend to remove all method bindings.

## Validation

Run from the Ascend repository. The full suite needs upstream test fixtures
including tests/v1/core/utils.py. Use a writable working directory for
Ascend runtime reports.

~~~bash
python tools/sawtooth/verify_baseline.py /path/to/reference-repo /path/to/stock-repo
python tools/sawtooth/check_cpu.py --full /path/to/stock-repo
~~~

For an A5 CPU-only test image add --offline-a5 to supply Triton's device
architecture query. The offline verifier compares the reviewed inputs and
shared policy bodies. Run the full tests and a fresh plugin startup to
exercise the patches. CPU results do not establish NPU equivalence.

## Hardware gate

On an idle node compare the original and isolated launch in turn using the same
1214 weights, PP2/PCP4, 10/10/12/8, DSpark 3, 16K chunks, graph options, Engram
guard, warmup and request data. Check real prompt and generated lengths,
response consistency, accepted/draft counts, cache deltas, preemptions,
per-round TTFT, TPOT and total throughput at cc64, cc128 and cc130.
Also exercise partial acceptance, cancellation and slot reuse. Reject the build
on deadlock, misordered worker acknowledgements, output corruption or regression.
