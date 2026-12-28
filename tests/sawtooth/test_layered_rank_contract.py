# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A completed command must match every rank, including non-output ranks."""

from types import SimpleNamespace

import pytest

from vllm_ascend.sawtooth.protocol import SawtoothExecution, SawtoothRoundCompleted, SawtoothRoundSubmitted
from vllm_ascend.sawtooth.rpc import validate_rpc_result


@pytest.mark.parametrize("bad_rank", range(8))
def test_round_completion_is_not_a_submission(bad_rank):
    owner = SimpleNamespace(world_size=8, output_rank=4, _sawtooth_round_slots=True)
    command = SawtoothExecution(0, 0, 2, 4, 0, 3, "plan")
    args = (SimpleNamespace(sawtooth_execution=command),)
    replies = [SawtoothRoundCompleted(command) for _ in range(8)]
    assert validate_rpc_result(owner, "execute_model", args, replies, None) is replies[4]
    with pytest.raises(RuntimeError, match="Incomplete"):
        validate_rpc_result(owner, "execute_model", args, replies[:-1], None)
    replies[bad_rank] = SawtoothRoundSubmitted(command)
    with pytest.raises(RuntimeError, match=f"rank {bad_rank}"):
        validate_rpc_result(owner, "execute_model", args, replies, None)
