# FINDERS

**FINDERS** is a unified and query-adaptive representation framework for heterogeneous user behavior. It organizes bidirectional denoising signals into reusable cross-modal and modality-specific factors, and then applies query-conditioned residual routing to emphasize the behavioral evidence required by each downstream task.

FINDERS is built on the diffusion language model backbone [`dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1`](https://huggingface.co/dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1), which is downloaded from Hugging Face during model initialization.

Given a behavioral profile and a query, FINDERS returns a compact, L2-normalized, 128-dimensional representation. The same encoder supports both shared representation services and scenario-specific prediction without maintaining separate models or feature stores.

## Unified and Adaptive Modes

| Mode         | Query                                  | Routing                            | Representation                           |
| ------------ | -------------------------------------- | ---------------------------------- | ---------------------------------------- |
| **Unified**  | A generic query shared across tasks    | Disabled with `gamma=0`            | A stable embedding reusable across tasks |
| **Adaptive** | A query describing the target scenario | Query-conditioned residual routing | A task-aware view of the same profile    |

Both modes share the same behavioral inputs, slots, encoder, and output interface. Routing adds scenario-relevant evidence to the unified base pathway rather than replacing or pruning it. Different queries can therefore produce different views of the same profile while preserving a common representation space.

## Quick Start

FINDERS requires Python 3.9 or newer and PyTorch 2.1 or newer. The pretrained diffusion backbone is automatically downloaded from Hugging Face when the model is first initialized.

```bash
python -m pip install -r requirements.txt
python train.py --stage both --steps 2
python infer.py
python infer.py --router
```

By default, FINDERS uses:

```text
dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1
```

## Input

`BehaviorQABatch` contains six token-ID tensors, a query, an optional answer target used during training, and a Boolean modality-availability mask:

```text
behaviors: Dict[str, LongTensor]   [batch_size, behavior_length]
query: LongTensor                  [batch_size, query_length]
answer: Optional[LongTensor]       [batch_size, answer_length]
modality_mask: BoolTensor          [batch_size, 6]
```

## Output

`train.py` prints the Stage-I and Stage-II training losses.

`infer.py` returns an L2-normalized user embedding tensor with shape `[batch_size, 128]`:

```text
tensor([[...],
        [...]])
```

Without `--router`, FINDERS returns the unified user embedding. With `--router`, it aggregates query-relevant slot evidence through the residual router and returns an adaptive user embedding.

Both modes expose the same `[batch_size, 128]` output interface. FINDERS can also be called directly in Python:

```python
unified_embedding = model.encode(batch, use_router=False)
adaptive_embedding = model.encode(batch, use_router=True)
```
