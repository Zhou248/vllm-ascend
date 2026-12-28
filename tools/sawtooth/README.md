# Layered PP checks

Use the unmodified vLLM repository at the revision in
`.github/vllm-main-verified.commit`. The source check only reads files.
Run the CPU suite after installing the vLLM and Ascend dependencies.
Use `--full` for the upstream scheduler fixtures.

```bash
python tools/sawtooth/verify_baseline.py /path/to/vllm
python tools/sawtooth/check_cpu.py /path/to/vllm
```

Before deployment, compare against native PP on the same hardware.
Check the generated tokens and speculative acceptance distributions, then
compare TTFT, TPOT and throughput with identical cache and graph budgets.
See [Layered PP](../../docs/source/user_guide/feature_guide/sawtooth_pipeline.md).
