import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mini_physical_ai.datasets.expert import ExpertTransitions, load_rollout_cases
from mini_physical_ai.models.language import WordTokenizer
from mini_physical_ai.evaluation.rollout import (
    pickup_command_pairs,
    run_rollouts,
    summarize_pickup_pairs,
    summarize_rollouts,
)
from mini_physical_ai.training.action import resolve_device, run_epoch
from mini_physical_ai.models.vla import VLA


def evaluate(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device, args.cpu_threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = WordTokenizer(checkpoint["vocabulary"])
    model = VLA(len(tokenizer)).to(device)
    model.load_state_dict(checkpoint["model_state"])

    archive = args.data_dir / f"{args.split}.npz"
    batches = DataLoader(ExpertTransitions(archive, tokenizer), batch_size=128)
    cases = load_rollout_cases(archive)
    report = {
        "split": args.split,
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "action_metrics": run_epoch(model, batches, device),
        "rollout": summarize_rollouts(cases, run_rollouts(model, tokenizer, cases, device)),
    }

    pairs = pickup_command_pairs(cases)
    if pairs:
        report["same_layout_pickup"] = summarize_pickup_pairs(run_rollouts(model, tokenizer, pairs, device))
    return report


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Evaluate a VLA policy on held-out MiniGrid episodes.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/vla/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/expert"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        report = evaluate(args)
        text = json.dumps(report, indent=2) + "\n"
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(text)
        print(text, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
