# SPDX-License-Identifier: Apache-2.0
"""Fixed-row, compute-only ACL graph pieces for a compact V4.1 CED tail."""

import torch
from vllm.logger import logger


class CompactGraphBucket:
    """Stages with different physical row counts own independent workspaces."""

    def __init__(self):
        self.pool = torch.npu.graph_pool_handle()
        self.execution_stream = None

    def bind_stream(self, stream):
        if self.execution_stream is None:
            self.execution_stream = stream
        return stream == self.execution_stream


class CompactLayerGraphs:
    """One physical worker, decoder layer and exact PCP row width.

    The worker submits on one compute stream. Attention, MoE, KV writes,
    row selection and output scatter stay in their original forward contexts.
    """

    def __init__(self, layer, rows, dtype, capture_stream, bucket):
        self.layer = layer
        device = layer.hc_attn_fn.device
        self.hidden = torch.zeros((rows, layer.hc_mult, layer.hidden_size), device=device, dtype=dtype)
        self.mix = torch.zeros((rows, layer.hc_mult), device=device, dtype=torch.float32)
        self.attention_out = torch.zeros((rows, layer.hidden_size), device=device, dtype=dtype)
        self.attn_graph = torch.npu.NPUGraph()
        self.ffn_graph = torch.npu.NPUGraph()
        self.bucket = bucket
        self.report_first_replay = False

        # Compile/initialize the local kernels before recording them.
        attn = layer.prepare_compact_attention(self.hidden, self.mix)
        layer.prepare_compact_ffn(self.attention_out, self.hidden, *attn[1:])
        with torch.npu.graph(self.attn_graph, pool=bucket.pool, stream=capture_stream):
            self.attn = layer.prepare_compact_attention(self.hidden, self.mix)
        with torch.npu.graph(self.ffn_graph, pool=bucket.pool, stream=capture_stream):
            self.ffn = layer.prepare_compact_ffn(self.attention_out, self.hidden, *self.attn[1:])

    def supports(self, hidden, mix):
        if (
            mix is None
            or hidden.shape != self.hidden.shape
            or mix.shape != self.mix.shape
            or hidden.dtype != self.hidden.dtype
            or mix.dtype != self.mix.dtype
            or hidden.device != self.hidden.device
            or mix.device != self.mix.device
        ):
            return False
        return self.bucket.bind_stream(torch.npu.current_stream(hidden.device))

    def run(self, positions, hidden, mix, input_ids):
        self.hidden.copy_(hidden)
        self.mix.copy_(mix)
        self.attn_graph.replay()
        x = self.layer.self_attn(positions, self.attn[0], None)
        if x.shape != self.attention_out.shape or x.dtype != self.attention_out.dtype:
            raise RuntimeError("Compact graph attention output contract changed")
        self.attention_out.copy_(x)
        self.ffn_graph.replay()
        residual, x, post, comb, next_mix = self.ffn
        x = self.layer.mlp(x, input_ids=input_ids, already_sequence_parallel=False)
        if self.report_first_replay:
            logger.info(
                "CED compact piecewise replay: layer=%d physical_rows=%d", self.layer.layer_idx, hidden.shape[0]
            )
            self.report_first_replay = False
        # Only owned tensors can escape this layer's reusable graph buffers.
        return self.layer.hc_post(x, residual, post, comb), next_mix.clone()


@torch.inference_mode()
def capture_compact_layers(model, layers, graphs):
    # Observed physical row counts for the 128K, cc4 PCP8 workload. Other
    # widths use the original compact path without changing attention masks.
    capture_stream = torch.npu.Stream()
    # Within each bucket all layer pieces replay in capture order on a single
    # compute stream. Each layer retains its graph outputs, and exports owned tensors.
    buckets = {rows: CompactGraphBucket() for rows in (128, 131)}
    entries = {}
    for layer_idx in layers:
        for rows, bucket in buckets.items():
            entries[layer_idx, rows] = CompactLayerGraphs(
                model.layers[layer_idx], rows, model.sawtooth_dtype, capture_stream, bucket
            )
            entries[layer_idx, rows].report_first_replay = layer_idx == layers.start
    graphs.update(entries)
    logger.info("Captured CED compact graph pieces for layers [%d,%d), row sizes 128/131", layers.start, layers.stop)
