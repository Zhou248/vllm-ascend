# SPDX-License-Identifier: Apache-2.0
"""Hardware selection and per-expert native fields for integer MoE."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.expert_transfer import expert_offload_method
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    HostExpertStore,
    W4A8ExpertAdapter,
    W8A8ExpertAdapter,
)
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("kind", [QuantType.W4A8, QuantType.W8A8, QuantType.W4A8MXFP, QuantType.W8A8MXFP, QuantType.NONE])
def test_native_quantization_gate(monkeypatch, device, kind):
    monkeypatch.setattr(expert_offload_method, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    config = SimpleNamespace()
    method = AscendFusedMoEMethod(SimpleNamespace(quant_type=kind), config)
    supported = {
        AscendDeviceType.A3: (QuantType.W4A8, QuantType.W8A8),
        AscendDeviceType.A5: (QuantType.W4A8MXFP, QuantType.W8A8MXFP),
    }
    if kind in supported.get(device, ()):
        assert expert_offload_method.ExpertOffloadMoEMethod(method, config, None).quant_method is method.quant_method
    else:
        with pytest.raises(ValueError, match="expert offload"):
            expert_offload_method.ExpertOffloadMoEMethod(method, config, None)


@pytest.mark.parametrize("kind", ["modelslim", "compressed", "int8"])
def test_native_bundle_reorders_all_fields(kind):
    layer = SimpleNamespace(activation="silu", local_num_experts=4)
    names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
    if kind == "modelslim":
        names.extend(["w13_scale_bias", "w2_scale_bias"])
    elif kind == "int8":
        names.extend(["w13_weight_offset", "w2_weight_offset"])
    for i, name in enumerate(names):
        setattr(layer, name, torch.arange(4, dtype=torch.float32).reshape(4, 1) + 10 * i)

    def process(bundle):
        if kind == "int8":
            bundle.w13_weight_scale_fp32 = bundle.w13_weight_scale.float()
        elif kind == "compressed":
            bundle.w13_scale_bias = bundle.w13_weight + 100
            bundle.w2_scale_bias = bundle.w2_weight + 100

    adapter_cls = W8A8ExpertAdapter if kind == "int8" else W4A8ExpertAdapter
    adapter = adapter_cls(layer, SimpleNamespace(process_weights_after_loading=process))
    store = HostExpertStore(layer, adapter.tensor_names)
    store.copy_from_layer(layer, pin_memory=False)
    rows = [3, 0, 2]
    result = adapter.load_experts(store, rows, "cpu")
    for name in names:
        torch.testing.assert_close(result[name], getattr(layer, name)[rows])
    if kind == "compressed":
        torch.testing.assert_close(result["w13_scale_bias"], layer.w13_weight[rows] + 100)
        torch.testing.assert_close(result["w2_scale_bias"], layer.w2_weight[rows] + 100)
    if kind == "int8":
        torch.testing.assert_close(result["w13_weight_scale_fp32"], layer.w13_weight_scale[rows])
