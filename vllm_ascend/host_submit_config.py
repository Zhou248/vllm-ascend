# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable host submission options, independent of process environment."""

from pydantic import ConfigDict, StrictBool

from vllm_ascend.config_utils import config


@config(config=ConfigDict(frozen=True))
class HostSubmitConfig:
    """Options under additional_config.ascend_host_submit.

    All default off. Callers retain their existing eligibility checks for
    Sawtooth, speculative decoding, graph capture and metadata ownership.
    """

    batch_seq_lens: StrictBool = False
    batch_positions: StrictBool = False
