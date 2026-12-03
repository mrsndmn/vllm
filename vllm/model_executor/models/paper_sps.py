# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-window paper SPS. Only real tokens persist in the paged KV cache."""

import torch
from torch import nn

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.ops.sps_prediction import sps_prediction_attention

from .llama import LlamaForCausalLM


class PaperSPSForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        p = vllm_config.parallel_config
        s = vllm_config.scheduler_config
        if (
            p.tensor_parallel_size,
            p.pipeline_parallel_size,
            p.data_parallel_size,
            s.max_num_seqs,
        ) != (1, 1, 1, 1):
            raise ValueError("Paper SPS requires one GPU and max_num_seqs=1")
        if vllm_config.kv_transfer_config is not None:
            # Transferred KV omits the EOS boundary of the cached prefix.
            raise ValueError("Paper SPS cannot restore document state from external KV")
        if (
            not vllm_config.model_config.enforce_eager
            or s.enable_chunked_prefill
            or s.async_scheduling
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.speculative_config
            or vllm_config.use_v2_model_runner
            or vllm_config.quant_config
            or vllm_config.lora_config
        ):
            raise ValueError(
                "Paper SPS requires eager V1, synchronous unchunked prefill, "
                "unquantized weights, no speculation or prefix caching"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            attn = layer.self_attn.attn
            if type(
                attn.impl
            ).__name__ != "TritonAttentionImpl" or attn.kv_cache_dtype not in (
                "auto",
                "bfloat16",
                "float16",
            ):
                raise ValueError("Paper SPS requires unquantized TRITON_ATTN KV")
        self.prediction_embedding = nn.Parameter(torch.empty(self.config.hidden_size))
        self.register_buffer(
            "next_doc_start", torch.zeros(1, dtype=torch.long), persistent=False
        )

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if inputs_embeds is not None or intermediate_tensors is not None:
            raise ValueError("Paper SPS requires text token IDs")
        real = self.model.embed_input_ids(input_ids)
        x = torch.stack(
            (real, self.prediction_embedding.expand_as(real)), dim=1
        ).flatten(0, 1)
        rope_positions = positions.repeat_interleave(2)
        # EOS belongs to the preceding document. A new request starts at zero.
        carry = torch.where(positions[:1] == 0, 0, self.next_doc_start)
        after = torch.where(input_ids == self.config.eos_token_id, positions + 1, 0)
        starts = torch.cat((carry, after)).cummax(0).values
        self.next_doc_start.copy_(starts[-1:])
        metadata = get_forward_context().attn_metadata
        residual = None
        for layer in self.model.layers:
            if residual is None:
                residual, norm = x, layer.input_layernorm(x)
            else:
                norm, residual = layer.input_layernorm(x, residual)
            attention = layer.self_attn
            qkv, _ = attention.qkv_proj(norm)
            q, k, v = qkv.split(
                [attention.q_size, attention.kv_size, attention.kv_size], -1
            )
            q, k = attention.rotary_emb(rope_positions, q, k)
            shape = (input_ids.numel(), 2, attention.num_heads, attention.head_dim)
            q, k, v = (t.reshape(shape) for t in (q, k, v))
            if metadata is None:  # vLLM memory profiling
                joined = torch.zeros_like(q)
            else:
                attn = attention.attn
                unified_kv_cache_update(
                    k[:, 0].contiguous(), v[:, 0].contiguous(), attn.layer_name
                )
                actual = metadata[attn.layer_name]
                assert isinstance(actual, TritonAttentionMetadata)
                args = (attn.kv_cache, actual.block_table, positions)
                # Real queries see real history plus their own real KV. Prediction
                # queries see real history through the current token plus their own KV.
                outputs = [
                    sps_prediction_attention(
                        q[:, i : i + 1],
                        k[:, i : i + 1],
                        v[:, i : i + 1],
                        *args,
                        doc_starts=starts[:-1],
                        exclude_current=(i == 0),
                    )
                    for i in range(2)
                ]
                joined = torch.cat(outputs, dim=1)
            x, _ = attention.o_proj(joined.reshape(x.shape))
            norm, residual = layer.post_attention_layernorm(x, residual)
            x = layer.mlp(norm)
        x, _ = self.model.norm(x, residual)
        return x[1::2].contiguous()
