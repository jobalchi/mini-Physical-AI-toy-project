import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from mini_physical_ai.training.action import resolve_device
from mini_physical_ai.datasets.wm import load_supervision
from mini_physical_ai.models.world_model import WorldModel


def losses(model: WorldModel, examples: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    tiles, labels, inputs, effects = examples
    perception = sum(cross_entropy(head, label) for head, label in zip(model.perception(tiles), labels.T))
    dynamics = sum(cross_entropy(head, label) for head, label in zip(model.dynamics(inputs), effects.T))
    return perception, dynamics


def train(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("Epochs and learning rate must be positive.")
    device = resolve_device(args.device, args.cpu_threads)
    torch.manual_seed(args.seed)
    train_examples = load_supervision(args.data_dir / "train.npz", device)
    val_examples = load_supervision(args.data_dir / "val.npz", device)
    model = WorldModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Training on {device} with {len(train_examples[0])} unique tile examples "
          f"and {len(train_examples[2])} unique action contexts.", flush=True)

    history = []
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_perception, train_dynamics = losses(model, train_examples)
        (train_perception + train_dynamics).backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_perception, val_dynamics = losses(model, val_examples)
        record = {
            "epoch": epoch,
            "train_perception_loss": train_perception.item(),
            "train_dynamics_loss": train_dynamics.item(),
            "val_perception_loss": val_perception.item(),
            "val_dynamics_loss": val_dynamics.item(),
        }
        history.append(record)
        total = record["val_perception_loss"] + record["val_dynamics_loss"]
        if total < best_loss:
            best_loss = total
            temporary = args.output_dir / ".best.pt.tmp"
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "seed": args.seed}, temporary)
            temporary.replace(args.output_dir / "best.pt")
        if epoch == 1 or epoch == args.epochs or epoch % 50 == 0:
            print(f"Epoch {epoch:03d} | validation perception loss {val_perception:.5f} | "
                  f"validation dynamics loss {val_dynamics:.5f}", flush=True)

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Train the MiniGrid World Model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/wm"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/wm"))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
