# Qwen3 SPS-MTP pilot

This experimental single-request implementation uses one Qwen3 backbone for
ordinary SPS prediction and MTP proposals. It requires an exported SPS checkpoint
whose architecture is `Qwen3SPSForCausalLM` and whose additional
`sps_prediction_embeddings` parameter contains the trained horizon embeddings.

The first slot defines the SPS verifier. Later slots produce deterministic
proposals for the tokens after the pending first-slot sample. vLLM's ordinary
rejection sampler handles these delta-distribution proposals, including when the
target uses temperature/top-p/top-k sampling. Extra slots see earlier prediction
states within their group, not sampled future tokens. No second draft model is
loaded.

Each target forward processes the real input block and prediction groups through
the same layers. The first slot verifies the candidate block in one traversal;
later slots prepare the next proposals. Only real-token KV is written into the
paged cache. Prediction attention reads causal real KV and its own group's causal
prediction slots. Real-token states never read prediction states.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/path/to/exported-sps-checkpoint",
    max_num_seqs=1,
    tensor_parallel_size=1,
    enforce_eager=True,
    async_scheduling=False,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    attention_config={"backend": "TRITON_ATTN"},
    speculative_config={
        "method": "custom_class",
        "model": "vllm.v1.spec_decode.sps_proposer.SPSProposer",
        "num_speculative_tokens": 3,
    },
)
outputs = llm.generate(["Hello"], SamplingParams(temperature=0.7, max_tokens=32))
```

Set `VLLM_USE_V2_MODEL_RUNNER=0` before starting the process. The draft length
must be smaller than the number of trained prediction embeddings. Omit
`speculative_config` to benchmark ordinary first-slot SPS with the same weights.
The pilot supports unquantized FP16/BF16 weights and KV, one request, one GPU,
eager execution or full decode CUDA graphs and the V1 GPU model runner.
For decode graphs, set `enforce_eager=False` and
`compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
"cudagraph_capture_sizes": [1, 2, 3, 4]}`. This captures the target decode
forward without Torch compilation; prefill remains outside the graph. The
proposer reads persistent GPU buffers updated by every graph replay. Draft
selection and rejection sampling remain outside the target graph.
Other configurations fail closed.
`max_model_len` must leave room for all active prediction slots within the
checkpoint's native rotary capacity (one slot even in the ordinary SPS baseline).
LoRA adapters and speculative proposers other than `SPSProposer` are rejected.
Production batching, prefill CUDA graphs, quantization and distributed execution
are outside this pilot. No speedup or unchanged parent-model quality is claimed.

The SPS experiment repository owns training/export and MMLU benchmarking. Pin
both its commit and this vLLM commit in the run manifest. Fresh main's Python and
Torch requirements and matching compiled extensions apply to this implementation;
an older installed vLLM is not a substitute for the modified source.

## Zero-window paper SPS language models

`PaperSPSForCausalLM` serves the original GPT-2-tokenized S, M and XL training
checkpoints. Real and prediction slots share a rotary position. Real keys remain
visible until EOS, and only the current prediction key is visible to its own
query. This architecture reads next-token logits from the prediction slot.

Export a trusted training checkpoint with the project PyTorch environment:

```bash
python tools/export_paper_sps.py /path/to/ckpt_final.pt /path/to/paper-sps-hf --tokenizer /path/to/gpt2
```

Use the patched vLLM installation on one GPU with the V1 model runner
(`VLLM_USE_V2_MODEL_RUNNER=0`). The engine queues requests one at a time and keeps each request’s KV local.
External KV connectors cannot restore SPS document boundaries.

```python
from vllm import LLM, SamplingParams

model = LLM(
    model="/path/to/paper-sps-hf", dtype="bfloat16", max_model_len=4096,
    enforce_eager=True, max_num_seqs=1, max_num_batched_tokens=4096,
    enable_chunked_prefill=False, enable_prefix_caching=False,
    async_scheduling=False, attention_config={"backend": "TRITON_ATTN"},
)
# Keep all padded vocabulary rows for prompt likelihood normalization.
# Constrain generation to valid GPT-2 token IDs, as in the training evaluator.
params = SamplingParams(temperature=0, max_tokens=8,
                        allowed_token_ids=list(range(50257)))
print(model.generate(["The capital of France is"], params)[0].outputs[0].text)
```

For multiple-choice scoring request `prompt_logprobs=1` for each prompt plus
candidate continuation and read the observed token's log probability at each
continuation position. Use raw prompt log probabilities.
