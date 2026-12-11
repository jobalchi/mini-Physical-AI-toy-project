import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mini_physical_ai.envs.grid_world import NUM_ACTIONS, MiniPhysicalEnv
from mini_physical_ai.models.wm_state import apply_effect, capture_scene, dynamics_features, scene_effect

SPLITS = ("train", "val", "test")


def collect_split(expert_archive: Path, output: Path) -> dict:
    with np.load(expert_archive, allow_pickle=False) as archive:
        records = {key: archive[key] for key in (
            "image", "command", "action", "reward", "terminated", "truncated", "seed",
            "layout_id", "step_idx",
        )}

    scenes, inputs, effects = [], [], []
    env = MiniPhysicalEnv()
    try:
        for index, action in enumerate(records["action"]):
            if records["step_idx"][index] == 0:
                observation, _ = env.reset(
                    seed=int(records["seed"][index]), options={"command": str(records["command"][index])},
                )
                if env.hash(size=32) != records["layout_id"][index]:
                    raise ValueError(f"Layout mismatch in {expert_archive} at row {index}.")
            if not np.array_equal(observation["image"], records["image"][index]):
                raise ValueError(f"Observation mismatch in {expert_archive} at row {index}.")

            current = capture_scene(env)
            candidate_inputs, candidate_effects = [], []
            for candidate in range(NUM_ACTIONS):
                branch = deepcopy(env)
                branch.step(candidate)
                next_scene = capture_scene(branch)
                effect = scene_effect(current, next_scene)
                if apply_effect(current, effect) != next_scene:
                    raise ValueError("The effect representation did not reproduce a simulator step.")
                candidate_inputs.append(dynamics_features(current, candidate))
                candidate_effects.append(effect)

            scenes.append(current)
            inputs.append(candidate_inputs)
            effects.append(candidate_effects)
            observation, reward, terminated, truncated, _ = env.step(int(action))
            if (reward, terminated, truncated) != (
                records["reward"][index], records["terminated"][index], records["truncated"][index],
            ):
                raise ValueError(f"Expert outcome mismatch in {expert_archive} at row {index}.")
    finally:
        env.close()

    features = np.asarray(inputs, dtype=np.uint8)
    np.savez_compressed(
        output,
        image=records["image"],
        tiles=np.asarray([scene.tiles for scene in scenes], dtype=np.uint8),
        position=np.asarray([scene.position for scene in scenes], dtype=np.uint8),
        heading=np.asarray([scene.heading for scene in scenes], dtype=np.uint8),
        carrying=np.asarray([scene.carrying for scene in scenes], dtype=np.uint8),
        destination=np.asarray([scene.destination for scene in scenes], dtype=np.uint8),
        dynamics_inputs=features,
        effects=np.asarray(effects, dtype=np.uint8),
    )
    return {
        "observations": len(scenes),
        "candidate_transitions": len(scenes) * NUM_ACTIONS,
        "local_input_combinations": len(np.unique(features.reshape(-1, 3), axis=0)),
    }


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Collect action-conditioned World Model supervision.")
    parser.add_argument("--expert-dir", type=Path, default=Path("data/expert"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/wm"))
    args = parser.parse_args(argv)
    try:
        if args.output_dir.exists():
            raise FileExistsError(f"The output directory already exists: {args.output_dir}")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as directory:
            staging = Path(directory) / "dataset"
            staging.mkdir()
            metadata = {}
            for split in SPLITS:
                metadata[split] = collect_split(args.expert_dir / f"{split}.npz", staging / f"{split}.npz")
                print(f"{split}: {metadata[split]}", flush=True)
            (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            staging.rename(args.output_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
