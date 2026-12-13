# PythonGPT from Scratch

[Русский](README.md) · **English** · [Experiment report in Russian](reports/report.md) · [All 96 generations](reports/generation.json)

I built a small decoder-only Transformer in PyTorch to continue Python code. My [seven source files](src/) cover data preparation, the model, training, evaluation, generation and experiments with attention and position encodings.

## My experiments

In [benchmark.py](src/benchmark.py), I check the properties of RoPE, causality and logit agreement between manual attention and SDPA. I then compare attention timings and separately measure speed and parameter counts for rotary and learned absolute positions.

Codex ran my original benchmark on an RTX 2070 with the default `config.yaml`.

| Comparison | Variant | Forward, ms | Training step, ms |
|:---|:---|---:|---:|
| Attention | Manual + RoPE | 16.05 | 53.57 |
| Attention | SDPA + RoPE | 8.39 | 34.07 |
| Positions | SDPA + Absolute | 6.36 | 29.10 |
| Positions | SDPA + RoPE | 8.13 | 33.60 |

In the first comparison, SDPA sped up the forward pass by **1.91×** and the training step by **1.57×**. The maximum logit difference was 1.91 × 10⁻⁶. Changing the second half of the input left the first half's logits unchanged in both implementations. The script creates fresh models for the position comparison, so SDPA + RoPE has two separate timings.

## Additional experiment with Codex

Following my experimental design, Codex trained both models from scratch on matched batches, audited the splits, measured peak memory and analyzed 96 generations. The results below come from that series. The repository includes the reports and figures without the auxiliary scripts.

In this paired run, **RoPE** reduced test perplexity by **24.0%**. Training took 45.36 seconds longer on the RTX 2070 (+15.8%). Absolute produced more parseable continuations, 5 of 48 compared with 2 of 48 for RoPE.

| After 10,000 steps | Absolute | RoPE |
|:---|---:|---:|
| Trainable parameters | 9,002,496 | 8,936,960 |
| Training loss, last 100 steps | 3.0896 | 2.7684 |
| Validation loss | 3.17748 | 2.88090 |
| Test loss | 3.27351 | 2.99951 |
| Test perplexity | 26.404 | 20.076 |
| Training time on an RTX 2070 | 287.35 s | 332.71 s |
| AdamW updates | 9,999 | 9,999 |
| GradScaler skips | 1 | 1 |
| Generations accepted by `ast.parse()` | 5/48 | 2/48 |

[![Raw training loss and trailing 100-step means](reports/plots/training_loss.png)](reports/plots/training_loss.png)

## Architecture

```mermaid
flowchart TD
    T["Byte-level BPE · 8,192 tokens"] --> E["Token embeddings · 256"]
    A["Absolute only · add position vectors"] -.-> E
    E --> B["6 pre-LN blocks · 8 heads of size 32"]
    R["RoPE only · rotate Q and K"] -.-> B
    B --> F["LayerNorm and linear projection"]
    F --> L["Next-token logits"]
```

Each block has two pre-normalized residual branches, causal self-attention and a 256 → 1024 → 256 MLP with GELU. The context length is 256 tokens. Input embeddings and the output projection have independent weights.

### How positions enter attention

**Absolute** adds a row of a learned `[256, 256]` table to each token embedding. **RoPE** rotates adjacent pairs of query and key coordinates. At position $p$, the angle for pair $i$ is $p\theta_i$, where $\theta_i=10000^{-2i/32}$. Values $V$ are unchanged.

$$
(R_m q)^\top(R_n k)=q^\top R_{n-m}k
$$

Shifting both positions by the same amount preserves the dot product. The largest measured difference between pairs (0, 5) and (10, 15) was **2.15 × 10⁻⁶**. Removing the position table saves **65,536 parameters (0.728%)**.

## Data for the paired runs

The [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) stream was filtered by license metadata to retain MIT, Apache-2.0, BSD-2-Clause and BSD-3-Clause files. A SHA-256 hash of each normalized repository name assigns it to a split. No repository or exact full-text hash appeared in two splits.

| Split | Selected documents | Documents in tensor | Tokens | Full windows |
|:---|---:|---:|---:|---:|
| Train | 30,000 | 12,941 | 40,000,000 | 156,249 |
| Validation | 1,000 | 182 | 500,000 | 1,953 |
| Test | 1,000 | 192 | 500,000 | 1,953 |

Byte-level BPE was trained only on the 30,000 training documents. Each encoded file ends with `[EOS]` before truncation. Each split reached its token cap partway through the final document. Exact round trips were verified before truncation, including indentation, tabs and line breaks. [Data audit](reports/data_audit.json) · [Dataset checks](reports/checks.json)

Both models started from scratch with seed 42. The initial shared weights, ordered batches and learning-rate values produced matching checksums. Training used SDPA, AdamW, FP16 autocast, GradScaler, a batch size of 16 windows of 256 tokens and a gradient norm limit of 1.0. The learning rate increased linearly to 0.0003 over 500 steps, then followed a cosine decay to 0.00003. Test evaluation followed both training runs.

[![Validation and test losses](reports/plots/loss.png)](reports/plots/loss.png)

[Learning rate](reports/plots/learning_rate.png) · [Perplexity](reports/plots/perplexity.png) · [Parameter counts](reports/plots/parameters.png) · [Exact metrics](reports/metrics.json)

## Additional performance and memory measurements

Codex measured one model at a time on the RTX 2070 for this series. The figures below use these timings. The table at the top comes from a separate run of my `benchmark.py`.

| Variant | Forward, ms | AdamW step, ms | Forward peak, MiB | Step peak, MiB |
|:---|---:|---:|---:|---:|
| Manual + RoPE | 15.21 | 50.54 | 132.7 | 1,050.6 |
| SDPA + RoPE | 7.79 | 32.41 | 133.4 | 763.0 |
| SDPA + Absolute | 6.29 | 28.38 | 133.9 | 763.5 |

With RoPE fixed, SDPA sped up the forward pass by **1.95×** and the training step by **1.56×** over manual attention. SDPA with absolute positions had the lowest latency. Each variant used the same inputs and FP16 autocast. After 10 warmups, the benchmark timed 50 forward passes and 20 training steps with CUDA synchronization. Memory is the peak PyTorch allocation for one model, measured with `torch.cuda.max_memory_allocated()`.

[![Manual attention and SDPA timings](reports/plots/attention.png)](reports/plots/attention.png)

[Position timings](reports/plots/positions.png) · [GPU memory](reports/plots/memory.png) · [Numerical tests and benchmarks](reports/benchmark.json)

## Code generation

Both models received the same four function headers, ending at the colon without a newline. Each prompt was sampled at all combinations of temperature `0.3 / 0.7 / 1.0 / 1.3` and top-k `10 / 40 / 100`. Each generation started with seed 42 and ended at `[EOS]` or 200 new tokens.

| Check | Absolute | RoPE |
| :--- | ---: | ---: |
| Full parse | 5/48 (10.4%) | 2/48 (4.2%) |
| Indented body | 48/48 | 48/48 |
| Indentation errors | 9/48 | 7/48 |
| Value returned or yielded | 14/48 | 6/48 |
| Topic match | 0/48 | 0/48 |
| Repeated tokens | 68.2% | 66.4% |
| Repeated trigrams | 39.0% | 35.8% |

Both models started every body with indentation. Later errors often involved unmatched brackets and unfinished docstrings. Only 7 of 96 full responses passed `ast.parse()`. None met the task-specific heuristic. For instance, RoPE generated a parseable `factorial` at temperature 0.7 and top-k 40 that returns `None`.

As temperature rose from 0.3 to 1.3, the share of repeated token trigrams fell from 82.4% to 5.6% for Absolute and from 76.8% to 9.6% for RoPE. At 1.3, all 24 outputs failed to parse.

At temperature 0.3, Absolute returned the same parseable `factorial` text at all three top-k values. It repeats the names `n_samples` and `n_shape`. Counting distinct texts only, 3 of 40 parsed for Absolute and 2 of 42 for RoPE. The main table counts every run.

Opening excerpts for `def fibonacci(n):` at the default temperature of 0.7 and top-k of 40. Errors and indentation are preserved.

**Absolute**

```python
def fibonacci(n):
    """Fetch a WHomeI.

    :param bp: the bpon_ah p.g.
    :param bp: anh of the bpon_bp.
```

**RoPE**

```python
def fibonacci(n):
    def flip(n, fort):
        f = fir.eye(n_samples)
        fut.set_n(fut._name)
        fut.set_n(fut.set_n(fut.shape))
        fut.set_n(fut)
        fut.set_n(fut.set_n(fut.shape), fut.set_n(fut)
```

[![Share of complete texts accepted by ast.parse](reports/plots/syntax.png)](reports/plots/syntax.png)

[All 96 outputs and scores](reports/generation.json) include truncated and repetitive samples. [Breakdown by prompt and setting](reports/generation_comparison.md). Generated code was never executed. Parse success covers the entire text. Indentation refers to the first non-comment line of the body. A function with a value-bearing return or yield counts as structurally complete, even if a later separate statement fails to parse. Topic matching additionally requires reading all arguments and using task-related operations. Repetition counts token occurrences beyond the first in each continuation, excluding EOS. These checks cannot establish algorithmic correctness.

## Running the project on Windows

Tested with Python 3.13.2, PyTorch 2.14.1+cu126, CUDA 12.6 and a GeForce RTX 2070. Use a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/). See [checks.json](reports/checks.json) for the other package versions.

```powershell
git clone https://github.com/Awuiga/pythongpt-from-scratch.git
Set-Location pythongpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

The benchmark uses random inputs and runs without a dataset or trained weights.

```powershell
python src/benchmark.py
```

Copy [Absolute](reports/config_absolute.yaml) or [RoPE](reports/config_rope.yaml) to `config.yaml`. RoPE is the default. Run `python src/data.py` once if you do not already have the tensors and tokenizer. Both configurations use the same local data and separate checkpoints.

```powershell
python src/train.py
python src/evaluate.py
python src/generate.py
```

Use an unused `checkpoint_path` to train from scratch. For evaluation and generation, select the configuration that matches your checkpoint. Data, tokenizer, tensors and weights are excluded from the repository.

My `data.py` hashes the original repository name. My `generate.py` supplies a newline after `def fibonacci(n):`. In the additional experiment, Codex normalized repository names, checked duplicates, matched initial shared weights and batch order, and left the newline up to the model. Standard runs can therefore produce different results. [Experiment details in Russian](reports/report.md)

## Limitations

There is one training run per architecture, a single sampling seed and four short prompts. This is a next-token model with a 256-token context. Long-context behavior and transfer to other tasks were not tested. Filtering relies on dataset license labels. Exact file hashes cannot rule out similar code fragments in different files.
