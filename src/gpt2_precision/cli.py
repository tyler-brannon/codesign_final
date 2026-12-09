"""Import the training stack only after parsing; --help works without torch."""
import argparse
from dataclasses import fields, replace
import json
from pathlib import Path

from .config import TrainConfig, load_config
from .formats import FORMATS, canonical_format


def add_config_arguments(parser, *, allowed=None):
    parser.add_argument("--config", help="YAML config file")
    defaults = TrainConfig()
    for field in fields(TrainConfig):
        if allowed is not None and field.name not in allowed:
            continue
        default = getattr(defaults, field.name)
        if isinstance(default, dict):  # YAML-only settings have no flag.
            continue
        kwargs = {"default": None}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        parser.add_argument("--" + field.name.replace("_", "-"), **kwargs)


def overrides_from(args):
    return {field.name: getattr(args, field.name) for field in fields(TrainConfig)
            if getattr(args, field.name, None) is not None}


def make_parser():
    parser = argparse.ArgumentParser(description="GPT-2 / WikiText weight-precision experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "prepare", "sweep", "show-config"):
        child = sub.add_parser(command)
        add_config_arguments(child)
        if command == "train":
            child.add_argument("--resume", help="last.pt checkpoint, with best.pt alongside it")
            child.add_argument("--stop-after-epochs", type=int, help="Pause at an epoch boundary")
        if command == "sweep":
            child.add_argument("--formats", nargs="+", default=list(FORMATS[:6]))
            child.add_argument("--evaluate-only", action="store_true", help="Compare without fine-tuning")
    child = sub.add_parser("evaluate")
    add_config_arguments(child, allowed={"cache_dir", "local_data_dir", "local_files_only", "device", "compute",
        "weight_format", "block_size", "quantize_embeddings", "context_length", "eval_stride",
        "eval_batch_size", "max_eval_tokens", "workers", "output", "allow_tf32", "deterministic"})
    child.add_argument("--checkpoint", help="best.pt, last.pt, or a packed export")
    child.add_argument("--packed", action="store_true")
    child.add_argument("--split", choices=("validation", "test"), default="test")
    child.add_argument("--keep-packed", action="store_true",
                       help="With --packed, keep weights packed in device memory and decode per layer")
    child = sub.add_parser("search", help="Choose a format per tensor; writes policy.yaml and a packed export")
    add_config_arguments(child)
    goal = child.add_mutually_exclusive_group(required=True)
    goal.add_argument("--max-loss-increase", type=float, help="Smallest mix within this validation loss increase (nats)")
    goal.add_argument("--target-bits", type=float, help="Most accurate mix within this average stored bits per weight")
    child.add_argument("--checkpoint", help="best.pt or last.pt; default: the configured pretrained model")
    child.add_argument("--candidates", nargs="+", default=[fmt for fmt in FORMATS if fmt != "fp32"])
    child.add_argument("--calibration-tokens", type=int, default=4096, help="Training tokens for profiling")
    child.add_argument("--selection-tokens", type=int, default=32768, help="Validation tokens for checking mixes")
    child.add_argument("--refine-rounds", type=int, default=1, help="Re-profiling rounds around the chosen mix")
    child = sub.add_parser("bench", help="Time packed against decoded weights and report memory")
    add_config_arguments(child, allowed={"device", "compute", "context_length", "eval_batch_size", "allow_tf32"})
    child.add_argument("--checkpoint", required=True, help="A packed export")
    child.add_argument("--repeats", type=int, default=20)
    child.add_argument("--output", help="JSON file to write")
    child = sub.add_parser("export")
    child.add_argument("--checkpoint", required=True)
    child.add_argument("--output", required=True)
    child.add_argument("--weight-format")
    child.add_argument("--block-size", type=int)
    child.add_argument("--quantize-embeddings", action=argparse.BooleanOptionalAction, default=None)
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    overrides = overrides_from(args)
    if args.command == "show-config":
        print(json.dumps(load_config(args.config, overrides).to_dict(), indent=2))
        return
    from .engine import evaluate_run, load_checkpoint, save_json, train, write_history
    if args.command == "export":
        from .export import export_packed
        from .model import build_model
        saved = load_checkpoint(args.checkpoint)
        # --output is a packed FILE for this command, not a run directory.
        overrides.pop("output", None)
        config = replace(TrainConfig(**saved["config"]), **overrides).validate()
        model = build_model(config, model_config=saved["model_config"], initialize=False)
        model.load_state_dict(saved["model"], strict=True)
        if Path(args.output).exists():
            parser.error("Export output already exists; choose a new filename")
        print(json.dumps(export_packed(model, config, args.output, source_epoch=saved["epoch"]), indent=2))
        return
    if args.command == "bench":
        from .runtime import benchmark
        overrides.pop("output", None)  # a JSON file here, not a run directory
        overrides["eval_stride"] = 1  # unused, but validated against the context length
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        result = benchmark(args.checkpoint, load_config(args.config, overrides), repeats=args.repeats)
        if args.output:
            save_json(args.output, result)
        print(json.dumps(result, indent=2))
        return
    if args.command == "search":
        from .search import search
        report = search(load_config(args.config, overrides), checkpoint_path=args.checkpoint,
                        candidates=args.candidates, max_loss_increase=args.max_loss_increase,
                        target_bits=args.target_bits, calibration_tokens=args.calibration_tokens,
                        selection_tokens=args.selection_tokens, refine_rounds=args.refine_rounds)
        print(json.dumps({key: report[key] for key in ("selected", "test", "storage")}, indent=2))
        return
    if args.command == "evaluate":
        if args.checkpoint and args.config:
            parser.error("With --checkpoint, its config is restored; use explicit CLI overrides")
        config = load_config(args.config, overrides) if not args.checkpoint else None
        result = evaluate_run(config, checkpoint_path=args.checkpoint, packed=args.packed,
                              overrides=overrides, split=args.split, keep_packed=args.keep_packed)
        if args.output:
            save_json(Path(args.output) / "evaluation.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.command == "train" and args.resume:
        if args.config:
            config = load_config(args.config, overrides)
        else:
            config = replace(TrainConfig(**load_checkpoint(args.resume)["config"]), **overrides).validate()
    else:
        config = load_config(args.config, overrides)
    if args.command == "prepare":
        from .data import prepare_data
        _, manifest = prepare_data(config)
        print(json.dumps(manifest, indent=2))
    elif args.command == "train":
        if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
            parser.error("--stop-after-epochs must be positive")
        result = train(config, resume=args.resume, stop_after_epochs=args.stop_after_epochs)
        if result["status"] == "paused":
            print(json.dumps(result, indent=2))
    elif args.command == "sweep":
        formats = [canonical_format(fmt) for fmt in args.formats]
        if len(set(formats)) != len(formats):
            parser.error("Each sweep format must be unique")
        root = Path(config.output)
        if any((root / fmt).exists() for fmt in formats) or (root / "comparison.json").exists():
            parser.error("Sweep output exists; choose a new --output directory")
        rows = []
        for fmt in formats:
            current = replace(config, weight_format=fmt, output=str(root / fmt))
            if args.evaluate_only:
                result = evaluate_run(current)
                metrics = result["metrics"]
                save_json(root / fmt / "evaluation.json", result)
                save_json(root / fmt / "config.json", current.to_dict())
                selected_epoch = None
                storage_bytes = None
            else:
                result = train(current)
                metrics = result["test"]
                selected_epoch = result["selected_epoch"]
                storage_bytes = result["storage"]["total_tensor_bytes"]
            rows.append({"weight_format": fmt, "compute": current.compute,
                "model": current.model, "dataset": current.dataset, "data_kind": result["data_kind"],
                "initialization": current.init, "seed": current.seed,
                "mode": "evaluate_only" if args.evaluate_only else "train",
                "selected_epoch": selected_epoch, "test_loss": metrics["loss"],
                "test_perplexity": metrics["perplexity"], "test_token_accuracy": metrics["token_accuracy"],
                "test_target_tokens": metrics["target_tokens"], "packed_tensor_bytes": storage_bytes})
            save_json(root / "comparison.json", rows)
            write_history(root / "comparison.csv", rows)
        print(json.dumps(rows, indent=2))
