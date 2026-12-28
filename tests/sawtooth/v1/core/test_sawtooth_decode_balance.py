# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No device or model is required to exercise these admission decisions."""

from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


def make_scheduler():
    # Keep production readiness and KV cost checks. Only fake the storage.
    s = Scheduler.__new__(Scheduler)
    s._balance_plain_decode = True
    s._decode_graph_caps = ()
    s.sawtooth_enabled = True
    s.sawtooth_balance_prefill_pairs = True
    s.sawtooth_pipeline_capacity = 3
    s.sawtooth_pair_head = True
    s.sawtooth_defer_dependent_decode = s.sawtooth_spec_decode_only = False
    s.pcp_world_size, s.decode_stagger, s.current_step = 4, 2, 10
    s.policy = SchedulingPolicy.FCFS
    s._pause_state = PauseState.UNPAUSED
    s.scheduler_config = NS(enable_chunked_prefill=True, long_prefill_token_threshold=0)
    s.scheduler_reserve_full_isl = s.need_mamba_block_aligned_split = False
    s.num_prefill_lookahead = s.num_spec_tokens = s.num_lookahead_tokens = 0
    s.num_waiting_for_streaming_input = s.cache_aware_window = 0
    s.local_prefill_interval = s.num_sampled_tokens_per_step = 1
    s.waiting, s.async_kv_waiting, s.kv_holding_waiting = [], [], []
    s.connector = s.aux_output_connector = s.ec_connector = s.lora_config = None
    s.max_model_len, s.block_size, s.prefix_replay_tokens = 8192, 128, 0
    s._sawtooth_prefill_lens = {}
    s.running = [
        NS(
            request_id=str(i),
            next_decode_eligible_step=10 if i < 43 else 11,
            is_finished=lambda: False,
            is_prefill_chunk=False,
            use_structured_output=False,
            resumable=False,
            has_encoder_inputs=False,
            mm_features=(),
            num_prompt_tokens=512,
            num_computed_tokens=520,
            num_tokens=521,
            num_tokens_with_spec=521,
            num_output_placeholders=0,
            num_in_flight_tokens=0,
            num_stale_output_tokens=0,
            max_tokens=128,
            status=RequestStatus.RUNNING,
        )
        for i in range(64)
    ]
    s.sawtooth_request_ledger = NS(
        allow_prefill_overlap=True,
        requests={r.request_id: NS(generation=i) for i, r in enumerate(s.running)},
    )
    s.kv_cache_manager = NS(
        block_pool=NS(get_num_free_blocks=lambda: 128),
        watermark_blocks=1,
        empty_kv_cache_blocks=NS(blocks=[]),
        coordinator=NS(get_num_blocks_to_allocate=lambda **kw: 1),
    )
    return s


class TestSawtoothDecodeBalance(TestCase):
    def test_pure_decode_only_caps_new_admissions(self):
        s = make_scheduler()
        self.assertEqual(s._plain_decode_pair_cap(256, 8192), 32)
        self.assertEqual(s._plain_decode_pair_cap(20, 8192), 20)
        self.assertEqual(s._plain_decode_pair_cap(256, 63), 256)
        s.running[0].next_decode_eligible_step = 9
        self.assertEqual(s._plain_decode_pair_cap(256, 8192), 256)

    def test_forecast_respects_prompt_budget(self):
        s = make_scheduler()
        s.running = s.running[:31] + s.running[35:]
        for r in s.running[31:]:
            r.next_decode_eligible_step = 11
        # 31/29 active D and four P completions. Move just one completion
        # to the partner, leaving 32/32 instead of 33/31 at handoff.
        ends = [1280, 2560, 3840, 5120]
        self.assertEqual(s._sawtooth_pd_cut(2560, 5120, 8161, 31, ends), 2432)
        self.assertEqual(s._sawtooth_pd_cut(2560, 5120, 2560, 31, ends), 2560)

    def test_first_decode_pair_protects_overdue_and_first_tokens(self):
        s = make_scheduler()
        s.running[42].next_decode_eligible_step = 9
        s._sawtooth_prefill_lens["41"] = 520
        s.current_step = 9
        s._pd_next = s._sawtooth_pd_handoff(10)
        s.current_step = 10
        held = s._sawtooth_pd_apply(256, 8192)
        self.assertEqual(held, frozenset(str(i) for i in range(30, 41)))
        self.assertIsNone(s._pd_next)
        self.assertEqual(s.running[42].next_decode_eligible_step, 9)

    def test_handoff_is_discarded_on_changed_admission(self):
        s = make_scheduler()
        hint = s._sawtooth_pd_handoff(10)
        self.assertIsNotNone(hint)
        for obj, name, value in [
            (s, "waiting", [object()]),
            (s, "current_step", 11),
            (s, "num_spec_tokens", 5),
            (s, "sawtooth_pipeline_capacity", 2),
            (s, "_pause_state", PauseState.PAUSED_ALL),
            (s.running[0], "num_stale_output_tokens", 1),
            (s.running[0], "use_structured_output", True),
            (s.sawtooth_request_ledger.requests["0"], "generation", 100),
            (s.kv_cache_manager.block_pool, "get_num_free_blocks", lambda: 0),
            (s, "sawtooth_can_schedule", lambda r: r is not s.running[0]),
        ]:
            with self.subTest(name=name), patch.object(obj, name, value):
                s._pd_next = hint
                self.assertIsNone(s._sawtooth_pd_apply(256, 8192))
                self.assertIsNone(s._pd_next)
