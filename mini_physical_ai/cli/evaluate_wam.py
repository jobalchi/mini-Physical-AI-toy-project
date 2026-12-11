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
from mini_physical_ai.models.wam import WAM
from mini_physical_ai.datasets.wam import ExpertChunks
from mini_physical_ai.training.forecast import run_forecast_epoch


def evaluate(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device, args.cpu_threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = WordTokenizer(checkpoint["vocabulary"])
    model = WAM(len(tokenizer), checkpoint["horizon"]).to(device)
    model.load_state_dict(checkpoint["model_state"])

    archive = args.expert_dir / f"{args.split}.npz"
    batches = DataLoader(ExpertTransitions(archive, tokenizer), batch_size=128)
    chunks = ExpertChunks(archive, args.state_dir / f"{args.split}.npz", tokenizer, model.horizon)
    chunk_batches = DataLoader(chunks, batch_size=128)
    cases = load_rollout_cases(archive)
    report = {
        "split": args.split,
        "checkpoint_epoch": checkpoint["epoch"],
        "horizon": model.horizon,
        "device": str(device),
        "action_metrics": run_epoch(model, batches, device),
        "forecast_metrics": run_forecast_epoch(model, chunk_batches, device, checkpoint["state_weight"]),
        "rollout": summarize_rollouts(cases, run_rollouts(model, tokenizer, cases, device)),
    }
    pairs = pickup_command_pairs(cases)
    if pairs:
        report["same_layout_pickup"] = summarize_pickup_pairs(run_rollouts(model, tokenizer, pairs, device))
    return report


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Evaluate WAM forecasts and closed-loop task success.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/wam/best.pt"))
    parser.add_argument("--expert-dir", type=Path, default=Path("data/expert"))
    parser.add_argument("--state-dir", type=Path, default=Path("data/wm"))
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
