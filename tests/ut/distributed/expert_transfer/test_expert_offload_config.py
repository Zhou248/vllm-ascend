# SPDX-License-Identifier: Apache-2.0
from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from vllm_ascend.ascend_config import AscendConfig, ExpertOffloadConfig, ExpertOffloadHostStorageConfig
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily
from vllm_ascend.distributed.expert_transfer.expert_offload_config import (
    resolve_expert_offload_topology,
    validate_expert_offload_config,
    validate_expert_offload_layer,
)


@pytest.fixture(autouse=True)
def a5_hardware(monkeypatch):
    profile = SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED)
    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.expert_offload_config.get_current_hardware_profile", lambda: profile
    )


def test_h2h_stats_requires_global_sharded_and_explicit_boolean():
    assert not ExpertOffloadConfig().log_h2h_stats
    with pytest.raises(ValueError, match="log_h2h_stats"):
        ExpertOffloadConfig(enabled=True, num_device_experts=2, log_h2h_stats=True)
    options = dict(enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"})
    config = ExpertOffloadConfig(**options, log_h2h_stats=True)
    assert config.log_h2h_stats and not config.log_transfer_wait
    for invalid in ("true", 1, None):
        with pytest.raises(ValueError, match="log_h2h_stats"):
            ExpertOffloadConfig(**options, log_h2h_stats=invalid)


def test_experts_per_bank_config():
    assert ExpertOffloadConfig().experts_per_bank == 2
    for count in (1, 4):
        config = TypeAdapter(ExpertOffloadConfig).validate_python(
            dict(enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"}, experts_per_bank=count)
        )
        assert config.experts_per_bank == count


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "2", None])
def test_invalid_experts_per_bank(count):
    with pytest.raises(ValueError, match="experts_per_bank"):
        ExpertOffloadConfig(experts_per_bank=count)


def make_configs():
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/models/target",
            enforce_eager=True,
            enable_sleep_mode=False,
            hf_text_config=SimpleNamespace(model_type="other_moe"),
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=4),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            enable_elastic_ep=False,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
        load_config=SimpleNamespace(load_format="auto"),
    )
    ac = SimpleNamespace(
        mix_placement=False,
        enable_force_eplb=False,
        enable_fused_mc2=0,
        multistream_overlap_shared_expert=False,
        rl_config=SimpleNamespace(enabled=False),
    )
    return vc, ac


@pytest.mark.parametrize(
    "options", [{"enabled": True, "num_device_experts": 4}, {"enabled": "true", "num_device_experts": "4"}]
)
def test_default_off_and_explicit_enable(options):
    disabled = ExpertOffloadConfig()
    assert not disabled.enabled and disabled.num_device_experts is None
    validate_expert_offload_config(disabled, None, None)
    config = TypeAdapter(ExpertOffloadConfig).validate_python(options)
    assert config.enabled is True and config.num_device_experts == 4
    validate_expert_offload_config(config, *make_configs())
    validate_expert_offload_layer(config, 8, 2)


@pytest.mark.parametrize(
    "method,async_scheduling", [(None, True), ("dspark", True), ("mtp", True), ("deepseek_mtp", False)]
)
def test_async_multi_request_and_checkpoint_drafting(method, async_scheduling):
    vc, ac = make_configs()
    vc.scheduler_config.async_scheduling = async_scheduling
    if method is not None:
        dspark = method == "dspark"
        vc.model_config.hf_text_config.model_type = "deepseek_v4" if dspark else "glm5_next_text"
        vc.speculative_config = SimpleNamespace(
            method=method,
            enforce_eager=True,
            enable_adaptive_verification=False,
            draft_model_config=SimpleNamespace(
                model=vc.model_config.model,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v4" if dspark else "glm5_next_mtp",
                    architectures=["DSparkDraftModel" if dspark else "Glm5NextMTPModel"],
                ),
            ),
        )
    validate_expert_offload_config(ExpertOffloadConfig(enabled=True, num_device_experts=68), vc, ac)


def test_full_decode_graph_configuration():
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    vc, ac = make_configs()
    vc.model_config.enforce_eager = False
    vc.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    validate_expert_offload_config(ExpertOffloadConfig(enabled=True, num_device_experts=68), vc, ac)


def make_pool_configs(protected=2, suffix=2, *, method="dspark", draft_tokens=5):
    vc, ac = make_configs()
    if method is not None:
        dspark = method == "dspark"
        vc.model_config.hf_text_config.model_type = "deepseek_v4" if dspark else "glm5_next_text"
        vc.speculative_config = SimpleNamespace(
            method=method,
            num_speculative_tokens=draft_tokens,
            enforce_eager=True,
            enable_adaptive_verification=False,
            draft_model_config=SimpleNamespace(
                model=vc.model_config.model,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v4" if dspark else "glm5_next_mtp",
                    architectures=["DSparkDraftModel" if dspark else "Glm5NextMTPModel"],
                ),
            ),
        )
    config = ExpertOffloadConfig(
        enabled=True,
        num_device_experts=84,
        protected_positions=protected,
        suffix_experts=suffix,
    )
    ac.expert_offload_config = config
    return config, vc, ac


@pytest.mark.parametrize("suffix", [0, 2])
def test_pool_validation_rejects_enabled_pool_before_disabled_offload_returns(suffix):
    config = TypeAdapter(ExpertOffloadConfig).validate_python(
        {"enabled": False, "protected_positions": 2, "suffix_experts": suffix}
    )
    with pytest.raises(ValueError, match="requires enabled expert offload"):
        validate_expert_offload_config(config, None, None)


@pytest.mark.parametrize("protected,suffix", [(None, 0), (None, 2), (2, None)])
@pytest.mark.parametrize("offload_enabled", [False, True])
def test_pool_validation_requires_both_parameters_before_any_early_return(protected, suffix, offload_enabled):
    config = ExpertOffloadConfig(
        enabled=offload_enabled,
        num_device_experts=84 if offload_enabled else None,
        protected_positions=protected,
        suffix_experts=suffix,
    )
    with pytest.raises(ValueError, match="protected_positions and.*suffix_experts.*together"):
        validate_expert_offload_config(config, None, None)


@pytest.mark.parametrize("protected,suffix", [(0, 2), (7, 2), (2, -1), (2, 7)])
def test_pool_validation_rejects_out_of_range_parameters(protected, suffix):
    config, vc, ac = make_pool_configs(protected, suffix)
    with pytest.raises(ValueError, match="protected_positions|suffix_experts"):
        validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize("protected,suffix", [(1, 0), (1, 6), (6, 0), (6, 6)])
def test_pool_validation_accepts_inclusive_parameter_boundaries(protected, suffix):
    validate_expert_offload_config(*make_pool_configs(protected, suffix))


@pytest.mark.parametrize(
    "method,draft_tokens",
    [(None, 5), ("mtp", 5), ("deepseek_mtp", 5), ("dspark", None), ("dspark", 0), ("dspark", -1)],
)
@pytest.mark.parametrize("suffix", [0, 2])
def test_pool_validation_requires_dspark_with_positive_draft_tokens(method, draft_tokens, suffix):
    config, vc, ac = make_pool_configs(suffix=suffix, method=method, draft_tokens=draft_tokens)
    with pytest.raises(ValueError, match="requires DSpark with a positive number of speculative tokens"):
        validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize("offload_enabled", [False, True])
@pytest.mark.parametrize("explicit_nulls", [False, True])
def test_pool_validation_keeps_native_routing_when_parameters_are_omitted(offload_enabled, explicit_nulls):
    options = {"protected_positions": None, "suffix_experts": None} if explicit_nulls else {}
    config = ExpertOffloadConfig(
        enabled=offload_enabled,
        num_device_experts=84 if offload_enabled else None,
        **options,
    )
    assert config.protected_positions is None and config.suffix_experts is None
    validate_expert_offload_config(config, *make_configs())


def test_pool_validation_runs_during_config_derivation():
    _, vc, ac = make_pool_configs(protected=0)
    with pytest.raises(ValueError, match="protected_positions"):
        AscendConfig.derive_and_validate(ac, vc)


@pytest.mark.parametrize(
    "field,value",
    [
        ("cache_recent_window", 32),
        ("cache_ema_beta", 0.9),
        ("cache_recent_weight", 1.0),
        ("cache_ema_weight", 0.5),
        ("cache_router_weight", 0.3),
        ("cache_age_weight", 0.01),
        ("cache_stats_log_interval", 0),
    ],
)
def test_cache_tuning_is_not_public_config(field, value):
    with pytest.raises(ValueError, match=field):
        TypeAdapter(ExpertOffloadConfig).validate_python({field: value})


def test_transfer_balancing_is_opt_in_for_global_shards():
    assert not ExpertOffloadConfig().balance_transfers
    with pytest.raises(ValueError, match="balance_transfers"):
        ExpertOffloadConfig(enabled=True, num_device_experts=2, balance_transfers=True)
    with pytest.raises(ValueError, match="balance_transfers"):
        ExpertOffloadConfig(enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"},
                            balance_transfers="invalid")


@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("log_wait", [False, True])
def test_transfer_wait_is_independent_of_placement(balance, log_wait):
    config = ExpertOffloadConfig(
        enabled=True,
        num_device_experts=42,
        host_storage={"mode": "global_sharded"},
        balance_transfers=balance,
        log_transfer_wait=log_wait,
    )
    assert config.log_transfer_wait is log_wait
    assert config.balance_transfers is balance


def test_transfer_wait_requires_global_shards_and_valid_bool():
    assert not ExpertOffloadConfig().log_transfer_wait
    with pytest.raises(ValueError, match="log_transfer_wait"):
        ExpertOffloadConfig(enabled=True, num_device_experts=2, log_transfer_wait=True)
    with pytest.raises(ValueError, match="log_transfer_wait"):
        ExpertOffloadConfig(
            enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"}, log_transfer_wait="invalid"
        )


def make_global_config(slots=32):
    return ExpertOffloadConfig(enabled=True, num_device_experts=slots, host_storage={"mode": "global_sharded"})


@pytest.mark.parametrize("v41", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_tp_checkpoint_dspark(v41, graph):
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    _, vc, ac = make_pool_configs()
    config = make_global_config(42)
    vc.parallel_config.tensor_parallel_size = 2
    vc.parallel_config.enable_expert_parallel = True
    vc.speculative_config.draft_tensor_parallel_size = 2
    if v41:
        vc.model_config.hf_text_config.model_type = "deepseek_v41_text"
        vc.speculative_config.draft_model_config.hf_config = SimpleNamespace(
            model_type="deepseek_v41", architectures=["DeepseekV41DSparkModel"]
        )
    vc.model_config.enforce_eager = not graph
    vc.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize(
    "case,match",
    [
        ("dp", "TP>1"),
        ("mtp", "requires DSpark"),
        ("pool", "expert-pool routing"),
        ("replicated", "draft_tensor_parallel_size"),
        ("empty", "positive num_speculative_tokens"),
        ("adaptive", "fixed verification"),
        ("draft_graph", "eager drafting"),
        ("external", "checkpoint-native"),
        ("wrong_arch", "checkpoint-native"),
    ],
)
def test_global_dspark_guards(case, match):
    _, vc, ac = make_pool_configs(method="mtp" if case == "mtp" else "dspark")
    config = make_global_config()
    vc.parallel_config.tensor_parallel_size = 1 if case == "dp" else 2
    vc.parallel_config.data_parallel_size = 2 if case == "dp" else 1
    vc.parallel_config.enable_expert_parallel = True
    spec = vc.speculative_config
    spec.draft_tensor_parallel_size = 1 if case == "replicated" else 2
    spec.enable_adaptive_verification = case == "adaptive"
    spec.enforce_eager = case != "draft_graph"
    if case == "pool":
        config = ExpertOffloadConfig(
            enabled=True,
            num_device_experts=42,
            host_storage={"mode": "global_sharded"},
            protected_positions=2,
            suffix_experts=2,
        )
    elif case == "empty":
        spec.num_speculative_tokens = 0
    elif case == "external":
        spec.draft_model_config.model = "/models/other"
    elif case == "wrong_arch":
        spec.draft_model_config.hf_config.architectures = ["DeepseekV41DSparkModel"]
    with pytest.raises(ValueError, match=match):
        validate_expert_offload_config(config, vc, ac)


def test_host_storage_defaults_preserve_local_offload():
    config = ExpertOffloadConfig(enabled=True, num_device_experts=4)
    assert config.host_storage.mode == "local"
    assert asdict(config)["num_device_experts"] == 4
    topology = resolve_expert_offload_topology(config, make_configs()[0].parallel_config)
    assert topology.expert_parallel_size == 1
    assert topology.global_num_device_experts(config.num_device_experts) == 4
    validate_expert_offload_layer(config, 8, 2, topology=topology, num_local_experts=8)


def test_nested_host_storage_is_typed_frozen_and_round_trips():
    ascend_config = AscendConfig(
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        expert_offload_config={
            "enabled": "true",
            "num_device_experts": "32",
            "host_storage": {"mode": "global_sharded"},
        }
    )
    config = ascend_config.expert_offload_config
    assert isinstance(config.host_storage, ExpertOffloadHostStorageConfig)
    assert config.enabled is True and config.num_device_experts == 32
    assert TypeAdapter(ExpertOffloadConfig).validate_python(asdict(config)) == config
    with pytest.raises(FrozenInstanceError):
        config.host_storage.mode = "local"
    with pytest.raises(FrozenInstanceError):
        config.num_device_experts = 64


@pytest.mark.parametrize("mode", ["legacy", "GLOBAL_SHARDED", "", None, True])
def test_host_storage_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="mode"):
        TypeAdapter(ExpertOffloadConfig).validate_python(
            {"enabled": True, "num_device_experts": 4, "host_storage": {"mode": mode}}
        )


@pytest.mark.parametrize(
    "options",
    [
        {"enable_multi_card": True},
        {"shard_per_rank": True},
        {"transport": {"inter_node": "tcp"}},
        {"graph": {"mc2_decode": True}},
        {"host_storage": {"mode": "global_sharded", "backing": "memfd_pinned"}},
    ],
)
def test_legacy_and_unimplemented_backend_switches_are_not_silently_ignored(options):
    with pytest.raises(ValueError):
        TypeAdapter(ExpertOffloadConfig).validate_python({"enabled": True, "num_device_experts": 4, **options})


@pytest.mark.parametrize("options", [{}, {"enabled": False}, {"enabled": "false"}])
def test_global_storage_requires_enabled_offload(options):
    with pytest.raises(ValueError, match="requires enabled expert offload"):
        TypeAdapter(ExpertOffloadConfig).validate_python(
            {"num_device_experts": 4, "host_storage": {"mode": "global_sharded"}, **options}
        )


@pytest.mark.parametrize("options", [{}, {"num_device_experts": None}, {"num_device_experts": 0}])
def test_enabled_offload_requires_positive_per_worker_capacity(options):
    with pytest.raises(ValueError, match="num_device_experts"):
        TypeAdapter(ExpertOffloadConfig).validate_python({"enabled": True, **options})


@pytest.mark.parametrize("tp,dp", [(1, 1), (1, 2), (1, 4), (2, 1), (4, 1)])
def test_static_ep_topology_uses_physical_tp_and_global_dp(tp, dp):
    vc, _ = make_configs()
    parallel = vc.parallel_config
    parallel.tensor_parallel_size, parallel.data_parallel_size = tp, dp
    parallel.enable_expert_parallel = True
    # The EP domain spans global DP, not a node's local DP or TP-only world size.
    parallel.data_parallel_size_local = 1
    parallel.world_size = tp
    topology = resolve_expert_offload_topology(make_global_config(), parallel)
    assert topology.tensor_parallel_size == tp and topology.data_parallel_size == dp
    assert topology.expert_parallel_size == tp * dp
    assert topology.global_num_device_experts(32) == 32 * tp * dp
    with pytest.raises(FrozenInstanceError):
        topology.expert_parallel_size = 1


@pytest.mark.parametrize("tp,dp,ep", [(2, 1, False), (2, 1, True), (1, 2, False), (1, 2, True), (1, 1, True)])
def test_local_storage_rejects_distributed_ownership(tp, dp, ep):
    vc, ac = make_configs()
    vc.parallel_config.tensor_parallel_size = tp
    vc.parallel_config.data_parallel_size = dp
    vc.parallel_config.enable_expert_parallel = ep
    config = ExpertOffloadConfig(enabled=True, num_device_experts=4)
    with pytest.raises(ValueError, match="local expert offload requires"):
        validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize("tp,dp", [(1, 1), (1, 2), (2, 1)])
def test_global_storage_requires_explicit_ep(tp, dp):
    vc, _ = make_configs()
    vc.parallel_config.tensor_parallel_size, vc.parallel_config.data_parallel_size = tp, dp
    with pytest.raises(ValueError, match="requires enable_expert_parallel=True"):
        resolve_expert_offload_topology(make_global_config(), vc.parallel_config)


@pytest.mark.parametrize("tp,dp", [(2, 2), (2, 4), (4, 2)])
def test_combined_tp_dp_is_outside_the_topology_contract(tp, dp):
    vc, _ = make_configs()
    vc.parallel_config.tensor_parallel_size, vc.parallel_config.data_parallel_size = tp, dp
    vc.parallel_config.enable_expert_parallel = True
    with pytest.raises(ValueError, match="TP>1 together with DP>1"):
        resolve_expert_offload_topology(make_global_config(), vc.parallel_config)


@pytest.mark.parametrize(
    "field", ["pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"]
)
def test_topology_requires_unpartitioned_pipeline_and_context(field):
    vc, _ = make_configs()
    setattr(vc.parallel_config, field, 2)
    with pytest.raises(ValueError, match=field + "=1"):
        resolve_expert_offload_topology(ExpertOffloadConfig(enabled=True, num_device_experts=4), vc.parallel_config)


@pytest.mark.parametrize("field", ["tensor_parallel_size", "data_parallel_size"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_topology_rejects_invalid_parallel_sizes(field, value):
    vc, _ = make_configs()
    setattr(vc.parallel_config, field, value)
    with pytest.raises(ValueError, match="positive integer " + field):
        resolve_expert_offload_topology(ExpertOffloadConfig(enabled=True, num_device_experts=4), vc.parallel_config)


@pytest.mark.parametrize("field", ["enable_eplb", "enable_elastic_ep"])
def test_topology_requires_static_ep(field):
    vc, _ = make_configs()
    vc.parallel_config.enable_expert_parallel = True
    setattr(vc.parallel_config, field, True)
    with pytest.raises(ValueError, match=field):
        resolve_expert_offload_topology(make_global_config(), vc.parallel_config)


@pytest.mark.parametrize("tp,dp", [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (1, 8), (8, 1)])
def test_global_runtime_accepts_single_axis_distributed_topologies(tp, dp):
    vc, ac = make_configs()
    vc.parallel_config.tensor_parallel_size, vc.parallel_config.data_parallel_size = tp, dp
    vc.parallel_config.enable_expert_parallel = True
    config = make_global_config()
    resolve_expert_offload_topology(config, vc.parallel_config)
    ac.expert_offload_config = config
    if tp * dp > 1:
        validate_expert_offload_config(config, vc, ac)
    else:
        with pytest.raises(ValueError, match="use host_storage.mode=local for a single worker"):
            AscendConfig.derive_and_validate(ac, vc)


@pytest.mark.parametrize(
    "slots,top_k,experts,valid",
    [(32, 6, 256, True), (2, 6, 256, True), (1, 4, 256, True), (1, 6, 256, False), (64, 6, 256, False)],
)
@pytest.mark.parametrize("tp,dp", [(1, 4), (4, 1)])
def test_global_capacity_is_per_worker_without_double_dividing(slots, top_k, experts, valid, tp, dp):
    vc, _ = make_configs()
    vc.parallel_config.tensor_parallel_size, vc.parallel_config.data_parallel_size = tp, dp
    vc.parallel_config.enable_expert_parallel = True
    config = make_global_config(slots)
    topology = resolve_expert_offload_topology(config, vc.parallel_config)
    assert topology.global_num_device_experts(slots) == 4 * slots
    if valid:
        validate_expert_offload_layer(config, experts, top_k, topology=topology, num_local_experts=experts // 4)
    else:
        with pytest.raises(ValueError, match="global resident slots"):
            validate_expert_offload_layer(config, experts, top_k, topology=topology, num_local_experts=experts // 4)


def test_global_layer_requires_explicit_topology():
    with pytest.raises(ValueError, match="requires a resolved"):
        validate_expert_offload_layer(make_global_config(), 256, 6)


def test_owner_shard_count_is_independent_of_resident_slots():
    vc, _ = make_configs()
    vc.parallel_config.data_parallel_size = 4
    vc.parallel_config.enable_expert_parallel = True
    config = make_global_config(32)
    topology = resolve_expert_offload_topology(config, vc.parallel_config)
    with pytest.raises(ValueError, match="canonical owner shard"):
        validate_expert_offload_layer(config, 256, 6, topology=topology, num_local_experts=32)
    with pytest.raises(ValueError, match="uniform owner shards"):
        validate_expert_offload_layer(config, 255, 6, topology=topology)


@pytest.mark.parametrize("slots,top_k,experts", [(1, 2, 8), (8, 2, 8), (9, 2, 8)])
def test_existing_single_worker_capacity_boundaries(slots, top_k, experts):
    config = ExpertOffloadConfig(enabled=True, num_device_experts=slots)
    with pytest.raises(ValueError, match="global resident slots"):
        validate_expert_offload_layer(config, experts, top_k)


@pytest.mark.parametrize("top_k,experts", [(0, 8), (-1, 8), (9, 8), (1, 0)])
def test_invalid_logical_expert_dimensions(top_k, experts):
    config = ExpertOffloadConfig(enabled=True, num_device_experts=2)
    with pytest.raises(ValueError, match="1 <= top_k <= num_experts"):
        validate_expert_offload_layer(config, experts, top_k)


@pytest.mark.parametrize("placement", ["round_robin", "unknown"])
def test_global_canonical_owner_requires_linear_placement(placement):
    config = ExpertOffloadConfig(
        enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"}
    )
    vc, _ = make_configs()
    vc.parallel_config.tensor_parallel_size = 2
    vc.parallel_config.enable_expert_parallel = True
    vc.parallel_config.expert_placement_strategy = placement
    with pytest.raises(ValueError, match="expert_placement_strategy=linear"):
        resolve_expert_offload_topology(config, vc.parallel_config)



@pytest.mark.parametrize('tp,dp', [(2, 1), (1, 2)])
def test_global_runtime_graph_topology_and_static_workers(tp, dp):
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    vc, ac = make_configs()
    vc.parallel_config.tensor_parallel_size, vc.parallel_config.data_parallel_size = tp, dp
    vc.parallel_config.enable_expert_parallel = True
    config = make_global_config()
    vc.model_config.enforce_eager = False
    vc.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE)
    for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        vc.compilation_config.cudagraph_mode = mode
        if dp == 1:
            validate_expert_offload_config(config, vc, ac)
        else:
            with pytest.raises(ValueError, match="requires enforce_eager=True"):
                validate_expert_offload_config(config, vc, ac)
    vc.model_config.enforce_eager = True
    vc.parallel_config.enable_fault_tolerance = True
    with pytest.raises(ValueError, match='without fault tolerance'):
        validate_expert_offload_config(config, vc, ac)
