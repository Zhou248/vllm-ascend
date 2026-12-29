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
    direct_shared_add: StrictBool = False
    batch_positions: StrictBool = False
    sas_stream_fastpath: StrictBool = False
    packed_inputs: StrictBool = False
    fused_input_prepare: StrictBool = False
    fused_draft_prepare: StrictBool = False
    fused_target_metadata: StrictBool = False
    fused_pcp_block_tables: StrictBool = False
    fused_rope_gather: StrictBool = False
    ced_compact_piecewise: StrictBool = False
