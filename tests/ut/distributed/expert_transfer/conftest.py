# SPDX-License-Identifier: Apache-2.0
"""CPU helpers: exercise native method bodies with layout and ACL doubles."""

import ast
import ctypes
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.expert_offload_config import ExpertOffloadTopology
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    ExpertOffloadManager,
    LayerOffloadBinding,
    MXFPExpertAdapter,
)
from vllm_ascend.distributed.expert_transfer.global_store.types import ExpertLayerKey
from vllm_ascend.quantization.nz import fp4_packed_nz, fp4_semantic_nz, mxfp8_nz
from vllm_ascend.quantization.quant_type import QuantType

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def load_hook_class():
    def load(path, class_name, methods, parent, namespace, *, helpers=()):
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        selected = [
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and (node.name in methods or node.name in helpers)
        ]
        assert methods <= {method.name for method in selected}
        for method in selected:
            method.decorator_list = [
                decorator
                for decorator in method.decorator_list
                if isinstance(decorator, ast.Name) and decorator.id in {"staticmethod", "classmethod"}
            ]
        fields = [node for node in cls.body if isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Constant)]
        module = ast.parse(f"from __future__ import annotations\nclass {class_name}(Parent):\n    pass\n")
        hook_class = module.body[1]
        assert isinstance(hook_class, ast.ClassDef)
        hook_class.body = [*fields, *selected]
        namespace = {**namespace, "Parent": parent}
        exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace)
        return namespace[class_name]

    return load


@pytest.fixture
def expert_factory(load_hook_class, monkeypatch):
    monkeypatch.setattr("vllm_ascend.quantization.nz.torch_npu.npu_format_cast", lambda tensor, *args, **kwargs: tensor)

    def make(
        kind="mxfp4",
        *,
        experts=6,
        top_k=2,
        slots=2,
        ep_size=1,
        ep_rank=0,
        use_dp=False,
        balance_transfers=False,
        log_transfer_wait=False,
        log_h2h_stats=False,
        experts_per_bank=2,
        model_id="test-model",
        layer_name="model.layers.0.mlp.experts",
        **cache_options,
    ):
        integer = kind in ("w4a8", "w8a8")
        if integer:
            from vllm_ascend.quantization.methods.w4a8 import w4a8
            from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic

            module = w4a8 if kind == "w4a8" else w8a8_dynamic
            cls = (
                w4a8.AscendW4A8DynamicFusedMoEMethod
                if kind == "w4a8"
                else w8a8_dynamic.AscendW8A8DynamicFusedMoEMethod
            )
            scheme = object.__new__(cls)
            scheme.quant_method = w4a8.ASCEND_QUANTIZATION_METHOD
            scheme.tp_size = 1
            monkeypatch.setattr(module, "draft_megamoe_requires_mxfp", lambda: True)
            monkeypatch.setattr(w8a8_dynamic, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
            monkeypatch.setattr(torch.Tensor, "npu", lambda t: t, raising=False)
        else:
            is_fp8 = kind == "mxfp8"
            filename, class_name = (
                ("w8a8/w8a8_mxfp8.py", "AscendW8A8MXFP8DynamicFusedMoEMethod")
                if is_fp8
                else ("w4a8/w4a8_mxfp4.py", "AscendW4A8MXFPDynamicFusedMoEMethod")
            )
            scheme = load_hook_class(
                "vllm_ascend/quantization/methods/" + filename,
                class_name,
                {"process_weights_after_loading"},
                object,
                {
                    "torch": torch,
                    "torch_npu": SimpleNamespace(
                        npu_format_cast=lambda tensor, *a, **k: tensor, float4_e2m1fn_x2=torch.uint8
                    ),
                    "MoEActivation": SimpleNamespace(SITU="situ"),
                    "get_current_vllm_config": lambda: None,
                    "use_cann_megamoe": lambda _: False,
                    "ACL_FORMAT_FRACTAL_NZ": 29,
                    "fp4_packed_nz": fp4_packed_nz,
                    "fp4_semantic_nz": fp4_semantic_nz,
                    "mxfp8_nz": mxfp8_nz,
                    "maybe_trans_nz_with_scale": lambda weight, scale, **k: (
                        weight.transpose(1, 2).contiguous(),
                        scale.transpose(1, 2).contiguous(),
                    ),
                    "is_internal_npu_format": lambda _: False,
                    "can_use_gmm_swiglu_oai_mx_quant": lambda *a, **k: False,
                },
                helpers={"_process_batched_weights", "_is_situ", "_w13_cast_spec"},
            )()
            scheme.group_size = 32
            scheme.quant_type = QuantType.W8A8MXFP if is_fp8 else QuantType.W4A8MXFP
        scheme.use_expert_weight_list = False
        layer = torch.nn.Module()
        local_experts = experts // ep_size
        layer.layer_name, layer.local_num_experts = layer_name, local_experts
        layer.top_k, layer.activation = top_k, "silu"
        layer.global_num_experts = experts
        layer.expert_map_manager = SimpleNamespace(
            ep_size=ep_size, ep_rank=ep_rank, global_num_experts=experts, local_num_experts=local_experts,
            placement_strategy="linear", tp_size=1, num_fused_shared_experts=0,
        )
        layer.moe_config = SimpleNamespace(device="cpu", is_sequence_parallel=False, has_bias=False)
        if integer:
            weights = scheme.get_weight(local_experts, 64, 64, torch.bfloat16)
            weights.update(scheme.get_dynamic_quant_param(local_experts, 64, 64, torch.bfloat16))
            for name, tensor in weights.items():
                layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
        else:
            for name in MXFPExpertAdapter.tensor_names:
                output = 128 if name.startswith("w13") else 64
                width = 2 if name.endswith("_scale") else (64 if is_fp8 else 32)
                dtype = torch.float8_e4m3fn if is_fp8 and name.endswith("_weight") else torch.uint8
                param = torch.nn.Parameter(torch.empty(local_experts, output, width, dtype=dtype), requires_grad=False)
                layer.register_parameter(name, param)
        layer._expert_offload_binding = LayerOffloadBinding(
            layer,
            scheme,
            ExpertOffloadConfig(
                enabled=True,
                num_device_experts=slots,
                balance_transfers=balance_transfers,
                log_transfer_wait=log_transfer_wait,
                log_h2h_stats=log_h2h_stats,
                experts_per_bank=experts_per_bank,
                host_storage={"mode": "global_sharded" if ep_size > 1 else "local"},
            ),
            topology=(
                ExpertOffloadTopology(1, ep_size) if use_dp else ExpertOffloadTopology(ep_size, 1)
            ) if ep_size > 1 else None,
            ep_rank=ep_rank,
            layer_key=ExpertLayerKey(model_id, "backbone", layer_name) if ep_size > 1 else None,
            **cache_options,
        )
        for name, param in layer.named_parameters():
            for local_row in range(local_experts):
                expert_id = ep_rank * local_experts + local_row
                value = 120 + expert_id if name.endswith("_scale") else expert_id + 1
                param.data[local_row].fill_(value)
        return layer, scheme

    return make


@pytest.fixture
def manager_factory():
    def make(*layers):
        for layer in layers:
            layer._expert_offload_binding.initialize_storage(layer)
        manager = ExpertOffloadManager()
        manager.initialize(torch.nn.ModuleList(layers))
        manager.get_comm = Mock(return_value=None)
        return manager

    return make


@pytest.fixture
def native_runtime(monkeypatch):
    calls: list[str | tuple[int, int]] = []
    allocations = []
    stream = Mock(npu_stream=123, synchronize=lambda: calls.append("sync"))
    npu = SimpleNamespace(
        current_stream=lambda _: stream,
        Stream=Mock(return_value=stream),
        synchronize=lambda: calls.append("sync"),
        set_device=lambda _: None,
        stream=lambda _: nullcontext(),
        _launch_host_func=Mock(side_effect=lambda stream, callback, arg: callback(arg)),
        _subscribe_report=Mock(),
        _unsubscribe_report=Mock(),
    )
    runtime = SimpleNamespace(
        get_npu_format=lambda _: 29,
        get_storage_size=lambda tensor: tensor.untyped_storage().nbytes() // tensor.element_size(),
    )
    empty = torch.empty

    def pinned_empty(*args, pin_memory=False, **kwargs):
        if pin_memory:
            allocations.append(args[0])
        return empty(*args, **kwargs)

    def memcpy(dst, capacity, src, size, direction, *args):
        assert capacity == size
        calls.append((direction, size))
        ctypes.memmove(dst, src, size)
        return 0

    monkeypatch.setattr(torch, "empty", pinned_empty)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: True)
    monkeypatch.setitem(sys.modules, "torch_npu", runtime)
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=SimpleNamespace(memcpy=memcpy, memcpy_async=memcpy)))
    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.expert_weight_transfer.torch",
        SimpleNamespace(device=lambda _: SimpleNamespace(type="npu"), npu=npu, uint8=torch.uint8),
    )
    return SimpleNamespace(calls=calls, allocations=allocations, stream=stream, npu=npu)
