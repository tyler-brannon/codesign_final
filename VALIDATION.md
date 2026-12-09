# Validation status

## Executed in the creation environment

- Python 3.12 syntax compilation for every source and test module: passed.
- Seven portable `unittest` tests: passed. These cover configuration presets,
  precision aliases, invalid settings, CLI overrides, and sliding-window targets.
- Exhaustive target coverage within the portable suite: passed for 10,608
  combinations of stream length, context length, and stride. Tokens 1 through
  N-1 are covered once, without gaps, duplicates, or future-only context.
- Source wheel build, archive integrity, and CLI execution from the built wheel:
  passed without importing PyTorch.
- All documented `python -m gpt2_precision` command lines: parsed successfully;
  applicable config files and overrides validated. This checks CLI consistency,
  not execution of training/evaluation commands.

Commands:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_portable.py -v
python -m compileall -q src tests
```

## Not executed here

PyTorch, Transformers, Datasets, and pytest were unavailable in this environment.
An attempt to install CPU PyTorch from its package index did not succeed.
Consequently, **the numerical/runtime test suite has not been run here**, and
neither has the synthetic training smoke run. The following are implemented
tests, not verified results:

- Native FP8 conversion, shared FP16 block-scale rounding, and STE gradients.
- GPT-2 FP32 logit parity against a randomly initialized Hugging Face model.
- Causal masking, tied embedding/output gradients, and gradient checkpointing.
- Packed export/evaluation equivalence and unique storage of tied weights.
- Token-weighted loss, perplexity, accuracy, and gradient accumulation.
- Epoch-boundary resume equivalence and CLI format sweeps.
- Preprocessing/cache behavior with local text.

No full WikiText run, pretrained-weight download, CUDA/AMP execution, measured
perplexity/accuracy, throughput benchmark, or hardware-memory result is bundled.
Do not interpret generated source code, synthetic examples, or a CI definition
as evidence of a successful training run.

## Reproduce the remaining checks

From the project root in a fresh environment with a supported PyTorch build:

```bash
python -m pip install -e '.[test]'
pytest -q
python -m gpt2_precision train --config configs/smoke.yaml
python -m gpt2_precision train --config configs/wikitext2.yaml \
  --max-train-rows 1000 --max-eval-tokens 4096 --max-steps 10 \
  --output runs/real-data-check
```

The included CPU GitHub Actions workflow runs pytest and the synthetic training
smoke preset once this project is placed at a repository's root and the workflow
is triggered. That workflow has not been run from this environment.
