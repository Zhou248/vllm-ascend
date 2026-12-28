# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nonblocking FIFO response collection and all-rank validation."""

from collections import deque
from collections.abc import Callable, Sized
from concurrent.futures import Future, InvalidStateError
from contextlib import suppress
from typing import Any

from .protocol import SawtoothRoundCompleted, SawtoothRoundSubmitted


class FutureWrapper(Future):
    def __init__(
        self,
        futures_queue: deque["FutureWrapper"],
        get_response: Callable[[], Any],
        aggregate: Callable = lambda x: x,
        response_ready: Callable[[], bool] | None = None,
        wait_for_response: Callable[[Sized, float], None] | None = None,
        *,
        poll_response: Callable[[], tuple[bool, Any]] | None = None,
        poll_check: Callable[[], None] | None = None,
    ):
        self.futures_queue = futures_queue
        self.get_response = get_response
        self.aggregate = aggregate
        # Non-blocking check for whether get_response() can return without
        # waiting. If None, poll() treats the response as ready (and blocks).
        self.response_ready = response_ready
        # Spins until get_response() is ready, the given collection is non-empty
        # or time.monotonic() reaches the given deadline.
        self.wait_for_response = wait_for_response
        self.poll_response = poll_response
        self.poll_check = poll_check
        super().__init__()
        self.futures_queue.appendleft(self)

    @property
    def can_poll(self) -> bool:
        return self.poll_response is not None

    def poll(self) -> bool:
        """Drain the native FIFO, retaining partial multi-rank RPC replies."""
        while not self.done():
            if self.can_poll and self.poll_check is not None:
                # Our deadline still applies behind an older no-deadline RPC.
                self.poll_check()
            future = self.futures_queue[-1]
            if self.can_poll and not future.can_poll:
                return False
            get_response = future.get_response
            if future.can_poll:
                try:
                    ready, response = future.poll_response()
                except Exception as error:
                    self.futures_queue.pop()
                    with suppress(InvalidStateError):
                        future.set_exception(error)
                    continue
                if not ready:
                    return False
                get_response = lambda response=response: response
            elif future.response_ready is not None and not future.response_ready():
                return False
            self.futures_queue.pop()
            future._wait_for_response(get_response)
        return True

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        # Drain any futures ahead of us in the queue.
        while not self.done():
            future = self.futures_queue.pop()
            future._wait_for_response()
        return super().result()

    def wait_briefly(self, pending: Sized, deadline: float) -> None:
        """Wait for the oldest uncollected response, until `pending` is non-empty
        or time.monotonic() reaches `deadline`. Call after poll() returns False."""
        wait_for_response = self.futures_queue[-1].wait_for_response
        if wait_for_response is not None:
            wait_for_response(pending, deadline)

    def _wait_for_response(self, get_response=None):
        try:
            response = self.aggregate((get_response or self.get_response)())
            with suppress(InvalidStateError):
                self.set_result(response)
        except Exception as e:
            with suppress(InvalidStateError):
                self.set_exception(e)


def validate_rpc_result(self, method, args, responses, unique_reply_rank):
    """Validate every physical rank before publishing the native reply rank."""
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
