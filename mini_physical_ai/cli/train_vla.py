import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mini_physical_ai.datasets.expert import ExpertTransitions, load_rollout_cases
from mini_physical_ai.models.language import WordTokenizer
from mini_physical_ai.evaluation.rollout import run_rollouts, summarize_rollouts
from mini_physical_ai.training.action import resolve_device, run_epoch
from mini_physical_ai.models.vla import VLA


def train(args: argparse.Namespace) -> None:
    if min(args.epochs, args.batch_size, args.rollout_every) < 1 or args.lr <= 0:
        raise ValueError("Epochs, batch size, rollout interval, and learning rate must be positive.")
    device = resolve_device(args.device, args.cpu_threads)
    torch.manual_seed(args.seed)

    train_archive = args.data_dir / "train.npz"
    val_archive = args.data_dir / "val.npz"
    with np.load(train_archive, allow_pickle=False) as data:
        tokenizer = WordTokenizer.from_commands(np.unique(data["command"]))

    train_batches = DataLoader(
        ExpertTransitions(train_archive, tokenizer), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_batches = DataLoader(ExpertTransitions(val_archive, tokenizer), batch_size=args.batch_size)
    val_cases = load_rollout_cases(val_archive)

    model = VLA(len(tokenizer)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Training on {device} with {len(train_batches.dataset)} transitions.", flush=True)

    history = []
    best_score = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_batches, device, optimizer)
        val_metrics = run_epoch(model, val_batches, device)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        message = (
            f"Epoch {epoch:02d} | train loss {train_metrics['loss']:.4f} | "
            f"validation action accuracy {val_metrics['accuracy']:.1%}"
        )
        if epoch == 1 or epoch == args.epochs or epoch % args.rollout_every == 0:
            val_results = run_rollouts(model, tokenizer, val_cases, device)
            summary = summarize_rollouts(val_cases, val_results)
            record["val_rollout"] = summary
            score = (summary["success_rate"], val_metrics["accuracy"])
            message += f" | validation task success {score[0]:.1%}"
            if best_score is None or score > best_score:
                best_score = score
                temporary = args.output_dir / ".best.pt.tmp"
                torch.save({
                    "model_state": model.state_dict(),
                    "vocabulary": list(tokenizer.words),
                    "epoch": epoch,
                    "seed": args.seed,
                    "val_rollout": summary,
                    "val_action_metrics": val_metrics,
                }, temporary)
                temporary.replace(args.output_dir / "best.pt")
                message += " | saved best checkpoint"

        history.append(record)
        print(message, flush=True)

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Train a VLA policy by behavior cloning.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/expert"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/vla"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rollout-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
