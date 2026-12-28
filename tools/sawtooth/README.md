# Sawtooth PP on A5 with stock vLLM 0.34.0

The Ascend package owns the policies, the execution code and an opt-in import
adapter. The service runs directly against the installed vLLM package. There
is no generated vLLM directory, source edit, Git invocation or installation
step at startup. The adapter still **changes 17 vLLM modules in memory**.
Use it only with the reviewed revision and the matching Ascend backend.

## Versions

| Component | Revision |
| --- | --- |
| vLLM input | 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca |
| vLLM behavior reference | 5b5fb0591b2721d2cf87932edd26b6555dff8fb8 |
| vLLM-Ascend reference | 5894bc168cd630e31272d3ae35123e641bde1215 |

## Activation and rollback

Use the usual compiled Ascend extension and a stock vLLM with Python source
files. Start in a clean directory. For a checkout with editable installs,
point ASCEND_ROOT at the vllm-ascend repository. For a wheel, use the directory
containing the vllm_ascend package. Restrict this environment to the service.

```bash
ASCEND_ROOT=/path/to/vllm-ascend
HOOK="$ASCEND_ROOT/vllm_ascend/patch/sawtooth"
PYTHONPATH="$HOOK:$ASCEND_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    bash /path/to/your-sawtooth-service.sh
```

Keep the service's existing model, PP options and
`additional_config.sawtooth_pipeline.enabled=true`. The script must preserve
the supplied path for the parent and all children. Avoid adding the hook to
a system-wide path. If a service already owns sitecustomize.py (e.g. a local
Engram initialization guard), leave its directory first and call the
following from that file before importing vLLM. Python runs only the first
sitecustomize module it finds. The explicit failure is important because
Python can otherwise log an exception and proceed with an incomplete start.

```python
try:
    from patch_sawtooth import install

    install()
except Exception as exc:
    raise SystemExit(f"Cannot activate Ascend sawtooth: {exc}") from exc
```

To run native PP, omit the hook and disable sawtooth in a fresh process. The
hook is process-wide even if a particular request or config uses native PP.
To roll back an experiment completely, start the previous service with its
original packages and launch command. Do not hot-swap an active engine.

## How the adapter works

The CLI can import config, model or RPC modules before platform and worker
patch initialization. Early registration prevents classes and aliases already
held by other modules from diverging. Import-time patching also preserves the
original scheduling loop and its local safety checks without maintaining
another copy of Scheduler.schedule. Both Ascend patch entry points verify
loaded modules. AscendConfig rejects an enabled service missing registration.

The loader validates each original SHA-256, exact hunk offsets and context,
and the adapted SHA-256 before publishing the finder. CRLF is normalized to LF.
The finder delegates every unlisted module to ordinary Python import. Only
the selected modules compile from memory, ignoring stale bytecode. Their
original file paths remain valid for traceback locations. Python linecache
is populated with the adapted lines, but external editors still show the
original files. Do not use a previously patched input or a sourceless wheel.
The manifest checks only the target files, not the entire installation.

## Validation

Run these from vllm-ascend, outside the service environment. The full suite
requires the original upstream tests directory and the corresponding Python
dependencies. Use a local reference checkout only for the AST comparison.

```bash
python tools/sawtooth/check_cpu.py /path/to/stock-repo
python tools/sawtooth/check_cpu.py --full /path/to/stock-repo
python tools/sawtooth/verify_baseline.py /path/to/reference-repo /path/to/stock-repo
```

## Ownership and review boundaries

* vllm_ascend/sawtooth/config.py and model.py define physical layer ownership,
  stage callables and carry schemas. Existing Ascend attention, CED, PCP,
  graph and draft code stays in its original backend modules.
* scheduler/eligibility.py, prefill.py, handoff.py, decode.py and cost.py
  implement eligibility, tail budgets, phase handoff, graph caps and scoring.
  admission.py composes them. The import adapters keep the original scheduling
  loop and its in-loop safety checks, including preemption, rollback and release.
* engine.py owns logical batches, slots and the submit/retire sequence.
  protocol.py owns request identity, generation and ledger updates.
  rpc.py matches FIFO responses and validates all physical ranks.
* pp_handler.py, input_plan.py, transport_config.py, decode_split.py and
  trace.py cover sample matching, row plans, transport, splitting and diagnostics.
* vllm_ascend/patch/sawtooth/v034 contains version-specific integration points. Review the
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
