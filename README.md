# GPT-2 precision experiments on WikiText

A PyTorch project for comparing **FP32, FP16, FP8 E4M3/E5M2, and blocks of 32
quantized weights with one shared FP16 scale** on GPT-2 language modeling.

Each training run selects its checkpoint by validation loss, then reports
**test loss, test perplexity, and next-token accuracy**. WikiText-2 and
WikiText-103 use their official separate train, validation, and test splits.

This is a portable **weight-quantization experiment**. Training keeps FP32
master parameters and AdamW state. It quantizes/dequantizes selected weights
on each forward pass using a straight-through gradient estimator. FP8 payloads
have real FP8 rounding, but matrix multiplication runs in FP32 or optional
FP16/BF16 autocast. This project does not implement native FP8 GEMMs, FP8
activations, FP8 gradients, or an end-to-end reproduction of the FP8 paper.

No measured WikiText results are bundled. See [VALIDATION.md](VALIDATION.md)
for checks actually run when this project was created.

## 1. Install

Use Python 3.10–3.13 in a fresh environment; Python 3.11 is used in CI.
Create the environment below, then install a PyTorch build appropriate for
your GPU/driver using the [official installer](https://pytorch.org/get-started/locally/)
before installing this package:

```bash
cd gpt2-precision
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# Install your chosen PyTorch build inside this environment.
python -m pip install -e '.[test]'
```

For CPU-only validation, install PyTorch before the editable package:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
```

The package requires PyTorch >=2.6 and pins Transformers 4.57.1 to keep the
pretrained-weight import interface stable. CPU tests target PyTorch 2.6.0;
other compatible versions have not been validated here. No CUDA-specific
FP8 hardware is required for the simulated FP8 modes.

## 2. Verify the installation without downloads

```bash
pytest -q
python -m gpt2_precision train --config configs/smoke.yaml
```

The smoke preset trains a tiny GPT-2 architecture on generated token patterns.
It exercises training, validation, test evaluation, checkpointing, and packed
export without downloading a model, tokenizer, or dataset. **Its results are
synthetic pipeline checks, not WikiText accuracy or GPT-2 benchmark results.**

Run directories are protected against accidental reuse. Choose a new `--output`
when repeating a completed experiment, or use `--resume` to continue one.

## 3. Train GPT-2 on WikiText

The default is **GPT-2 small** (12 blocks, 12 heads, width 768), fine-tuned from
`openai-community/gpt2`. The native PyTorch implementation uses causal
multi-head self-attention, pre-LayerNorm residual blocks, a 4×-width GELU MLP,
learned position embeddings, and a tied token embedding/output matrix.

```bash
# Download and cache separate token streams. Optional; train does this automatically.
python -m gpt2_precision prepare --config configs/wikitext2.yaml

# FP32 baseline
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format fp32 --output runs/wt2-fp32

# Blocks of 32 FP8 E4M3 values, each with one FP16 scale
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format block_fp8_e4m3 --block-size 32 --output runs/wt2-block32

# WikiText-103, same default numerical settings
python -m gpt2_precision train --config configs/wikitext103.yaml \
  --weight-format block_fp8_e5m2 --output runs/wt103-block32
```

The full model is trained; this is not LoRA. Presets are starting configurations,
not tuned accuracy claims. WikiText-2 is the smaller initial experiment. Full
WikiText-103 training and repeated sweeps can take substantial time.

For a quick real-data test, limit preprocessing and optimizer steps:

```bash
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --max-train-rows 1000 --max-eval-tokens 4096 --max-steps 10 \
  --output runs/wt2-quick
```

`max_train_tokens` limits use of already prepared tokens; it does **not** reduce
initial tokenization memory. `max_train_rows` limits text before tokenization.
Token caps and resulting target counts are recorded. A capped test result is
not a full-test benchmark.

### Train from scratch or change model size

```bash
python -m gpt2_precision train --config configs/from_scratch.yaml \
  --weight-format fp8_e4m3 --output runs/wt2-scratch-e4m3

python -m gpt2_precision train --config configs/wikitext2.yaml \
  --model gpt2-medium --output runs/wt2-medium
```

Models: `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`, and `tiny`.
`tiny` requires `--init random` and supports up to 128 input tokens. The other
models support up to 1024. Scratch initialization trains the GPT-2 architecture
on the selected corpus; it does not recreate GPT-2's original pretraining data
or training budget. Fine-tuning and scratch runs should be reported separately.

## 4. Change weight precision

Set `weight_format` in YAML or pass `--weight-format` on any training command.
CLI values override YAML. `M5M2` is accepted as an alias for **E5M2**.

| `weight_format` | Encoded weight payload | Scaling |
| --- | --- | --- |
| `fp32` | FP32 | None |
| `fp16` | FP16 | None; round to FP16, then return to compute precision |
| `fp8_e4m3` | PyTorch E4M3FN bytes | One FP32 scale per selected tensor |
| `fp8_e5m2` | PyTorch E5M2 bytes | One FP32 scale per selected tensor |
| `block_fp8_e4m3` | E4M3FN bytes | One FP16 scale per block, default 32 weights |
| `block_fp8_e5m2` | E5M2 bytes | One FP16 scale per block, default 32 weights |
| `block_int8` | Signed INT8 | One FP16 scale per block; optional comparison |

By default, this applies to attention Q/K/V and output projections, MLP
projections, token embeddings/the tied output head, and position embeddings.
Biases and LayerNorm parameters remain FP32.

To quantify sensitivity of the transformer projections while leaving embeddings
and the tied output head in FP32:

```bash
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format block_fp8_e4m3 --no-quantize-embeddings \
  --output runs/wt2-projections-only
```

The token embedding and output head always share one master parameter. They
use the same quantized tensor during each forward pass, and packed files store
that shared matrix once.

### Mixed precision

Without `layer_formats`, one `weight_format` applies to every selected weight.
To vary precision by layer, add this YAML-only mapping of parameter-name globs
to formats. The first matching rule wins, and anything unmatched uses
`weight_format`:

```yaml
weight_format: block_fp8_e4m3
layer_formats:
  transformer.wte.weight: block_int8
  transformer.h.0.*: fp16
  transformer.h.11.*: fp16
```

```bash
python -m gpt2_precision evaluate --config configs/mixed_example.yaml \
  --max-eval-tokens 4096
```

Names follow `transformer.h.N.attn.c_attn.weight`, `transformer.h.N.attn.c_proj.weight`,
`transformer.h.N.mlp.c_fc.weight`, `transformer.h.N.mlp.c_proj.weight`,
`transformer.wte.weight`, and `transformer.wpe.weight`. `*` also matches dots,
so `transformer.h.1*` includes blocks 10 and 11; use `transformer.h.1.*` for
block 1 alone. `transformer.wte.weight` sets the format of the tied output head
too. A pattern that matches no weight is an error, and `--no-quantize-embeddings`
overrides rules for embeddings. Rules are saved with checkpoints and packed
files. `block_size` is shared by all block formats. In a sweep, `--formats`
replaces only the fallback `weight_format`; the rules still apply.

### Search for a mix, and sweep goals

`search` chooses a format per tensor for one goal. `sweep_goals.py` repeats it
for several goals and compares size, loss, and perplexity:

```bash
python sweep_goals.py --device cuda
python sweep_goals.py --device cuda --loss-goals 0.01 0.05 --bit-goals 6 8 --output runs/short-sweep
```

Default goals are validation loss increases of 0.002, 0.005, 0.01, 0.02, 0.05,
and 0.1 nats, and averages of 4.5, 5, 6, 7, 8, 9, 10, and 12 bits per weight. The
output directory holds `summary.csv`, `summary.json`, a chart if matplotlib is
installed, and one complete search directory per goal. Repeat the same command
to resume. Choose a goal from validation results; use test results only to
report it. The `better_uniform` column names any single format that beats
the mix on that goal, which can happen because the search assumes that errors add.

### Run the sweep on Lonestar6

Clone the project on `$SCRATCH`. This project needs Python 3.10-3.13, while TACC
documents a 3.9 module. If `module spider python3` lists nothing newer, install
Python 3.11 once in an `idev` session, using `uv` from PyPI:

```bash
idev -p gpu-a100-dev -N 1 -n 1 -t 1:00:00
module load python3/3.9.7
python3 -m venv $SCRATCH/uv-env
$SCRATCH/uv-env/bin/python -m pip install uv
export UV_PYTHON_INSTALL_DIR=$SCRATCH/python UV_CACHE_DIR=$SCRATCH/uv-cache
$SCRATCH/uv-env/bin/uv python install 3.11
export PYTHON_BIN=$(ls -d $SCRATCH/python/cpython-3.11.*/bin/python3.11 | head -n 1)
```

Check the setup in that session, then submit the job from a login node:

```bash
bash check_server.sh   # --help lists options
exit
sbatch sweep.slurm     # from the project directory
```

Submit the job again to resume after a time limit. `$SCRATCH` files that are not
accessed for ten days can be purged, so copy results elsewhere.

### Block definition and scale rounding

Each selected weight tensor is flattened in contiguous row-major order. Linear
matrices use PyTorch's `[output, input]` layout, including after the GPT-2
pretrained import transposes Hugging Face Conv1D weights. Blocks may cross row
boundaries but never cross tensors. The final block is zero padded.

For a block with values `w`, the reconstruction is:

```text
scale = FP16(clamp(max(abs(w)) / format_max, 2^-24, 65504))
payload = round_to_format(clamp(w / FP32(scale), -format_max, format_max))
reconstructed = FP32(payload) * FP32(scale)
```

An all-zero block has scale 1. E4M3FN uses maximum magnitude 448, E5M2 57344,
and INT8 127. **The scale is rounded to FP16 before payload quantization** in
both training and export. Scales are recomputed from current weights and are
not trainable parameters. FP16 subnormal scales are allowed; exceptionally
small or large weights can underflow or saturate. FP16 weight mode follows the
ordinary FP16 cast, including possible overflow.

A full 32-weight block uses `32 × 8 + 16 = 272 bits`, or **8.5 bits/weight**,
before padding, unquantized parameters, and file metadata. This is an arbitrary
FP16 shared-scale scheme, not the power-of-two scale format commonly called
MXFP8. Packed byte counts describe storage, not training GPU memory.

## 5. Choose arithmetic independently

| `compute` | Matrix arithmetic | Notes |
| --- | --- | --- |
| `fp32` | FP32 | Default for comparisons isolating weight rounding |
| `amp_fp16` | CUDA FP16 autocast where supported | Gradient scaling enabled |
| `amp_bf16` | BF16 autocast where supported | CPU or supported CUDA hardware |

```bash
# Conventional FP16 mixed precision, with FP32 master weights
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format fp32 --compute amp_fp16 --device cuda --output runs/wt2-amp

# FP16-rounded weights plus FP16 mixed-precision arithmetic
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format fp16 --compute amp_fp16 --device cuda --output runs/wt2-fp16

# Simulated block FP8 weights with CUDA BF16 arithmetic
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --weight-format block_fp8_e4m3 --compute amp_bf16 --device cuda \
  --batch-size 1 --grad-accum-steps 16 --gradient-checkpointing \
  --output runs/wt2-block-bf16
```

For a controlled precision study, keep `compute`, embedding policy, training
budget, dataset caps, tokenization, and evaluation windows identical across
formats. TF32 is disabled unless `--allow-tf32` is supplied. These fake-quantized
FP8 modes may be slower and use more working memory than the FP32 baseline.
They do not establish native FP8 hardware speedups or energy savings.

If GPU memory is limited, reduce batch size or context length and enable
gradient checkpointing. Increase gradient accumulation to retain the number
of sequences per update. A full accumulation group has approximately
`batch_size × grad_accum_steps × context_length` target tokens; final groups
can be smaller and are normalized by their actual token count.

## 6. Compare formats

```bash
python -m gpt2_precision sweep --config configs/wikitext2.yaml \
  --formats fp32 fp16 fp8_e4m3 fp8_e5m2 block_fp8_e4m3 block_fp8_e5m2 \
  --output runs/wt2-comparison

# Compare the pretrained model's sensitivity before any fine-tuning
python -m gpt2_precision sweep --config configs/wikitext2.yaml --evaluate-only \
  --formats fp32 fp16 fp8_e4m3 block_fp8_e4m3 \
  --output runs/wt2-pretrained-comparison
```

Sweeps run sequentially. Each format starts independently from the same
pretrained model or random initialization seed, with the same shuffle and
dropout seeds. `comparison.csv` and `comparison.json` are updated after each
completed format. Run additional sweeps with different `--seed` values to
measure variation; one seed does not establish statistical significance.

Use validation results for tuning. Do not repeatedly tune formats or
hyperparameters against test metrics.

## 7. Evaluation and outputs

```bash
python -m gpt2_precision evaluate --checkpoint runs/wt2-block32/best.pt
python -m gpt2_precision evaluate --checkpoint runs/wt2-block32/weights.packed.pt --packed

# Pretrained baseline without fine-tuning
python -m gpt2_precision evaluate --config configs/wikitext2.yaml --split test

# More context during evaluation; use the same settings for every format
python -m gpt2_precision evaluate --checkpoint runs/wt2-block32/best.pt \
  --context-length 1024 --eval-stride 512 --output runs/wt2-block32-eval1024
```

`evaluate` prints JSON. An explicit `--output DIRECTORY` also writes
`evaluation.json`. Checkpoints restore their saved config; pass individual CLI
overrides instead of `--config` when evaluating a checkpoint. A master checkpoint
can be evaluated with another `--weight-format` for post-training quantization.
A packed artifact has a fixed format and is decoded once without re-quantization.

| Training artifact | Contents |
| --- | --- |
| `summary.json` | Selected epoch, validation/test metrics, precision, storage sizes, token counts |
| `history.csv` | Per-epoch training and validation metrics, LR, skipped optimizer updates |
| `best.pt` | FP32 master weights chosen by minimum validation loss; inference/re-export |
| `last.pt` | Latest weights, optimizer, scaler, RNG, progress; resumable |
| `weights.packed.pt` | Selected model's packed low-precision weights and shared scales |
| `config.json` | Resolved training settings |
| `data.json` | Preprocessing protocol, cache/source identity, used-token hashes/counts |
| `environment.json` | Python/PyTorch versions and compute device |

Perplexity is `exp(sum(negative_log_likelihood) / number_of_scored_tokens)`.
Accuracy is the percentage of scored next tokens whose highest-logit prediction
matches the target. Lower loss/perplexity and higher accuracy are better.
Perplexity is computed from the aggregate token loss, never by averaging batch
perplexities. Overflowing perplexity is represented by JSON `null` with an
explicit `perplexity_overflow` flag.

Training uses adjacent chunks and retains the tail with ignored padding labels.
Evaluation uses overlapping windows. A length-L input predicts L next tokens;
the last target lies immediately after its input window. Context-only targets
and padding are masked. Every token after the first in each split is scored
**exactly once**, including the final partial window. There is no cross-split
context. Position indices restart at zero for each window.

`eval_stride` controls the number of new targets in later windows. Smaller
strides give more context but require more computation. This external-label
protocol differs slightly in window boundaries from Hugging Face examples
that shift labels inside the model and score L-1 targets for a length-L input.
Perplexities should only be compared under the same tokenizer, preprocessing,
context size, stride, and target protocol. Token accuracy is not directly
comparable with CIFAR image accuracy.

### Tokenization and offline data

The default `joined` protocol tokenizes `"\n\n".join(split["text"])` separately
for every WikiText split, without adding BOS/EOS or filtering blank rows. It
retains the dataset's raw text conventions. This can require substantial host
RAM for WikiText-103: the joined text and tokenizer's token list temporarily
coexist. Afterwards, training memory-maps compact uint32 token files.

For bounded-memory WikiText tokenization, set `--tokenization line_eos`. That
mode encodes each nonblank row separately and appends one GPT-2 EOS token. It
changes the corpus and metrics; compare it only with runs using the same
protocol. It is not a drop-in equivalent of `joined` benchmark preprocessing.

For local text, provide `--local-data-dir PATH` containing `train.txt`,
`validation.txt`, and `test.txt`, plus a cached/local GPT-2 tokenizer via
`--tokenizer PATH` in training/prepare. Local `joined` mode preserves each
file's text rather than inserting separators between lines. File hashes
invalidate stale caches when local text changes.

Use `prepare` online once, then `--local-files-only` with cached model/tokenizer
assets and prepared tokens. Offline checkpoint/packed evaluation needs the
prepared tokens but no pretrained-model download. Set `HF_HUB_OFFLINE=1` and
`HF_DATASETS_OFFLINE=1` if desired. The synthetic smoke preset needs none of
these downloads. Cache keys include dataset/tokenizer revisions and protocol;
pin `dataset_revision`, `model_revision`, and `tokenizer_revision` to commit
IDs for longer-term reproducibility. Remove only a chosen token-cache directory
to deliberately refresh an unpinned `main` revision.

## 8. Resume and export

```bash
python -m gpt2_precision train --resume runs/wt2-block32/last.pt

# Pause cleanly after one epoch of the ORIGINAL schedule, then resume later
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --stop-after-epochs 1 --output runs/paused
python -m gpt2_precision train --resume runs/paused/last.pt

# Export a master checkpoint with another precision
python -m gpt2_precision export --checkpoint runs/wt2-fp32/best.pt \
  --weight-format block_fp8_e4m3 --block-size 32 --output runs/repacked-e4m3.pt
```

Resume is at saved **epoch boundaries**. An interrupted partial epoch restarts
from the last completed checkpoint. Keep `best.pt` beside `last.pt` so the
previous validation winner remains available. The original epochs, optimizer
schedule, data hashes, and precision settings are checked. Change `--output`
to a fresh directory if desired; the earlier best checkpoint is copied there.
Changing device is allowed but can change numerical results. Exact reproducibility
requires the same software, hardware, numerical settings, and deterministic
kernels. Mid-epoch resumption, DDP, and multi-GPU training are not implemented.

`max_steps` is a cap on optimizer-step attempts, including FP16 AMP updates
skipped after overflow. The count of skipped updates is reported. If the cap
ends partway through an epoch, validation runs on those final weights before
selection. Warmup is clamped to the available budget for very short runs.

The packed file contains byte payloads and FP16/FP32 scales, plus unquantized
parameters and architecture metadata. It has no optimizer state. Evaluation
currently expands it to FP32 working tensors, so compressed file size is not
resident inference memory. The file is specific to this package, not a Hugging
Face `save_pretrained` directory.

## 9. Project layout and checks

```text
src/gpt2_precision/
  config.py         YAML settings and validation
  formats.py        Precision names and aliases
  quantization.py   FP8/FP16/INT8 rounding, block scales, STE
  model.py          GPT-2 architecture and pretrained-weight conversion
  windows.py        Sliding-window target bookkeeping
  data.py           WikiText preprocessing, cache, shifted labels
  engine.py         AdamW, accumulation, AMP, metrics, checkpoints
  export.py         Packed encoding and tied-parameter restoration
  cli.py            Train, evaluate, sweep, prepare, export, show-config
```

```bash
pytest -q
# Configuration and window coverage checks without PyTorch:
PYTHONPATH=src python -m unittest discover -s tests -p test_portable.py -v
python -m gpt2_precision show-config --config configs/wikitext2.yaml
```

Tests cover FP8 bytes/scale rounding, block boundaries, STE gradients, GPT-2
causality and Hugging Face FP32 parity, tied weights, packed round trips,
overlap/padding masks, token-weighted accumulation, checkpoint resumption, and
CLI smoke runs. The GitHub Actions workflow installs CPU dependencies and runs
them without downloading pretrained weights or WikiText during tests.

## References

- [GPT-2 architecture and pretrained checkpoints](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/gpt2)
- [WikiText dataset and dataset licenses](https://huggingface.co/datasets/Salesforce/wikitext)
- [Perplexity and sliding-window evaluation](https://huggingface.co/docs/transformers/en/perplexity)
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)

Model weights and datasets are downloaded separately under their respective
licenses; neither is bundled in this source archive.
