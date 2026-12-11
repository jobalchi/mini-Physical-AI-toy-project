import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mini_physical_ai.datasets.expert import RolloutCase, channels_first, load_rollout_cases
from mini_physical_ai.models.planning import WorldModelPolicy
from mini_physical_ai.evaluation.rollout import (
    pickup_command_pairs,
    run_policy_rollouts,
    summarize_pickup_pairs,
    summarize_rollouts,
)
from mini_physical_ai.training.action import resolve_device
from mini_physical_ai.datasets.wm import scenes_from_labels
from mini_physical_ai.models.world_model import WorldModel


@torch.inference_mode()
def prediction_metrics(model: WorldModel, archive_path: Path, device: torch.device) -> dict:
    with np.load(archive_path, allow_pickle=False) as data:
        labels = scenes_from_labels(data)
        images = channels_first(data["image"])
        inputs = torch.from_numpy(data["dynamics_inputs"]).reshape(-1, 3).long().to(device)
        effects = torch.from_numpy(data["effects"]).reshape(-1, 3).long().to(device)

    scenes = []
    for batch in images.split(128):
        scenes.extend(model.perception.decode(batch.to(device)))
    predictions = torch.stack([head.argmax(dim=1) for head in model.dynamics(inputs)], dim=1)
    exact_matches = sum(prediction == label for prediction, label in zip(scenes, labels))
    return {
        "observations": len(labels),
        "scene_exact_accuracy": exact_matches / len(labels),
        "candidate_transitions": len(effects),
        "joint_effect_accuracy": float(predictions.eq(effects).all(dim=1).float().mean()),
    }


def evaluate(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device, args.cpu_threads)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = WorldModel().to(device)
    model.load_state_dict(checkpoint["model_state"])
    policy = WorldModelPolicy(model, device)

    def rollout(cases: list[RolloutCase]):
        return run_policy_rollouts(
            cases, lambda images, active: policy.choose_actions(images, [cases[i].command for i in active]),
        )

    cases = load_rollout_cases(args.expert_dir / f"{args.split}.npz")
    report = {
        "split": args.split,
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "prediction_metrics": prediction_metrics(model, args.data_dir / f"{args.split}.npz", device),
        "rollout": summarize_rollouts(cases, rollout(cases)),
        "fallback_decisions": policy.fallback_decisions,
    }
    pairs = pickup_command_pairs(cases)
    if pairs:
        report["same_layout_pickup"] = summarize_pickup_pairs(rollout(pairs))
    return report


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Evaluate the World Model and its planner in MiniGrid.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/wm/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/wm"))
    parser.add_argument("--expert-dir", type=Path, default=Path("data/expert"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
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
