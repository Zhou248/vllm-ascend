# Sawtooth PP on A5 with vLLM 0.34.0

This is an opt-in port of the two-repository DeepSeek V4.1 Flash 1214 baseline.
The stock vLLM checkout and installation remain read-only. The adapter set
still changes the behavior of 17 vLLM modules in a **private runtime**.
This is not a stock-plugin-only implementation. The patch format lets us
review the insertion points without copying large upstream functions into
the Ascend repository. Only use the matching package and runtime together.

## Versions

| Component | Revision |
| --- | --- |
| vLLM input | 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca |
| vLLM behavior reference | 5b5fb0591b2721d2cf87932edd26b6555dff8fb8 |
| vLLM-Ascend reference | 5894bc168cd630e31272d3ae35123e641bde1215 |

## Prepare

Use a built vLLM installation, an ABI-compatible Ascend build and the original
CANN environment. Run in the Ascend repository. Select a fresh absolute directory
on a filesystem visible at the same path to all worker processes.

```bash
ASCEND_ROOT=$PWD
RUNTIME=/path/to/new-runtime
python tools/sawtooth/prepare.py --source /path/to/stock/vllm --target "$RUNTIME"
python tools/sawtooth/check_cpu.py "$RUNTIME"
python tools/sawtooth/verify_baseline.py /path/to/reference-repo "$RUNTIME"
```

The input directory contains the package's __init__.py. Git is required to apply
the reviewed hunks. The builder checks input and output hashes for every touched
module. It does not authenticate an entire checkout. A wheel that does not ship
the source files, a different release, and the former patched vLLM are unsuitable.
There is no write to the original checkout, interpreter-wide startup hook,
or service-time generation. Make sure build artifacts such as the Ascend custom
ops are available alongside the selected backend.

## Launch and rollback

Start in a clean working directory outside either source checkout. Scope
the following environment to one service (including spawned children).

```bash
cd "$RUNTIME"
PYTHONPATH="$RUNTIME:$ASCEND_ROOT${PYTHONPATH:+:$PYTHONPATH}" bash /path/to/baseline-launch.sh
```

Keep any previous Engram registration guard first if required. Verify the
loaded package paths before measuring. Use the original unmodified pair of
packages and the original launch command in a fresh process for rollback.
Never change packages under a running engine. For a stock-native control, use
the isolated upstream installation without the runtime or these custom options.

## Ownership and review boundaries

* vllm_ascend/sawtooth/config.py and model.py define physical layer ownership,
  stage callables and carry schemas. Existing Ascend attention, CED, PCP,
  graph and draft code stays in its original backend modules.
* scheduler/eligibility.py, prefill.py, handoff.py, decode.py and cost.py
  implement eligibility, tail budgets, phase handoff, graph caps and scoring.
  admission.py composes them. The private adapters keep the original scheduling
  loop and its in-loop safety checks, including preemption, rollback and release.
* engine.py owns logical batches, slots and the submit/retire sequence.
  protocol.py owns request identity, generation and ledger updates.
  rpc.py matches FIFO responses and validates all physical ranks.
* pp_handler.py, input_plan.py, transport_config.py, decode_split.py and
  trace.py cover sample matching, row plans, transport, splitting and diagnostics.
* tools/sawtooth/v034 contains version-specific integration points. Review the
  patch, not a regenerated copy of the entire upstream package. Never reuse the
  version hashes for a different upstream implementation.
* Tests in tests/sawtooth include upstream fixture-dependent tests. The portable
  selection uses pytest, CPU PyTorch and vLLM Python dependencies. The broader
  scheduler tests need the matching upstream test package (tests.v1.core.utils)
  and integration environment. verify_baseline.py checks syntax trees after
  normalizing module paths and inlining four extracted scheduler hooks. It
  cannot prove distributed correctness, import order or performance.

## Hardware gate

On an idle node compare the original and isolated launch in turn using the same
1214 weights, PP2/PCP4, 10/10/12/8, DSpark 3, 16K chunks, graph options, Engram
guard, warmup and request data. Check real prompt and generated lengths,
response consistency, accepted/draft counts, cache deltas, preemptions,
per-round TTFT, TPOT and total throughput at cc64, cc128 and cc130.
Also exercise partial acceptance, cancellation and slot reuse. Reject the build
on deadlock, misordered worker acknowledgements, output corruption or regression.
