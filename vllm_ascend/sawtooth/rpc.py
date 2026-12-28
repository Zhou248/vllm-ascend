# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nonblocking FIFO response collection and all-rank validation."""

from .protocol import SawtoothRoundCompleted, SawtoothRoundSubmitted


def validate_rpc_result(self, method, args, responses, unique_reply_rank):
    """Validate every physical rank before publishing the native reply rank."""
    if not isinstance(responses, list) or len(responses) != self.world_size:
        raise RuntimeError("Incomplete Layered PP rank responses")
    command = getattr(args[0], "sawtooth_execution", None) if method == "execute_model" and args else None
    if command is not None:
        for rank, response in enumerate(responses):
            if getattr(self, "_sawtooth_round_slots", False):
                valid = isinstance(response, SawtoothRoundCompleted) and response.execution == command
            elif command.is_last_round:
                valid = response is None
            else:
                valid = isinstance(response, SawtoothRoundSubmitted) and response.execution == command
            if not valid:
                raise RuntimeError(f"Invalid sawtooth submission from rank {rank} for command {command.command_seq}")
    # PP2/TP4 replies on rank 4, not rank 7. All other replies were checked.
    rank = self.output_rank if unique_reply_rank is None else unique_reply_rank
    return responses[rank]
