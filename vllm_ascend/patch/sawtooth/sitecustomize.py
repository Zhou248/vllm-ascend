# SPDX-License-Identifier: Apache-2.0
"""Only active when this directory is explicitly placed on PYTHONPATH."""

try:
    from patch_sawtooth import install

    install()
except Exception as exc:
    raise SystemExit(f"Cannot activate Ascend sawtooth: {exc}") from exc
