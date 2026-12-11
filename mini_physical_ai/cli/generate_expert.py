import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from minigrid.core.actions import Actions

from mini_physical_ai.envs.demonstrations import replay_expert, save_transitions
from mini_physical_ai.envs.grid_world import COMMANDS, VERBS, MiniPhysicalEnv, format_command

DEFAULT_TRANSITIONS = 7_500
DEFAULT_OUTPUT_DIR = Path("data/expert")
SPLITS = ("train", "val", "test")
EVAL_LAYOUT_FRACTION = 0.10


def collect_layouts(min_transitions: int, rng: np.random.Generator) -> list[list[dict]]:
    """Collect one successful episode per task for each distinct starting layout."""
    env = MiniPhysicalEnv()
    layouts = []
    seen_layouts = set()
    transition_count = 0
    episode_id = 0

    try:
        while transition_count < min_transitions or len(layouts) < len(SPLITS):
            layout_seed = int(rng.integers(0, np.iinfo(np.int64).max))
            env.reset(seed=layout_seed)
            layout_id = env.hash(size=32)
            if layout_id in seen_layouts:
                continue

            targets = sorted(
                (obj.color, obj.type) for obj in env.grid.grid if obj and obj.can_pickup()
            )
            target_indices = rng.choice(len(targets), size=len(VERBS), replace=False)
            layout = []
            for verb, index in zip(VERBS, target_indices):
                command = format_command(verb, *targets[index])
                _, episode = replay_expert(env, layout_seed, command, episode_id)
                if episode[0]["layout_id"] != layout_id:
                    raise RuntimeError(f"The starting layout changed for {command!r}.")
                layout.extend(episode)
                episode_id += 1

            seen_layouts.add(layout_id)
            layouts.append(layout)
            transition_count += len(layout)
    finally:
        env.close()

    return layouts


def generate_dataset(output_dir: Path, min_transitions: int, seed: int) -> dict:
    if min_transitions < 1:
        raise ValueError("The requested transition count must be positive.")
    if output_dir.exists():
        raise FileExistsError(f"The output directory already exists: {output_dir}")

    rng = np.random.default_rng(seed)
    layouts = collect_layouts(min_transitions, rng)
    rng.shuffle(layouts)
    eval_count = max(1, round(len(layouts) * EVAL_LAYOUT_FRACTION))
    layout_splits = (
        layouts[:-2 * eval_count],
        layouts[-2 * eval_count:-eval_count],
        layouts[-eval_count:],
    )
    metadata = {
        "seed": seed,
        "requested_transitions": min_transitions,
        "transitions": 0,
        "split_by": "layout_id",
        "splits": {},
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging_dir = Path(temporary) / "dataset"
        staging_dir.mkdir()
        for split, split_layouts in zip(SPLITS, layout_splits):
            transitions = [row for layout in split_layouts for row in layout]
            starts = [row for row in transitions if row["step_idx"] == 0]
            save_transitions(staging_dir / f"{split}.npz", transitions)
            metadata["splits"][split] = {
                "layouts": len(split_layouts),
                "episodes": len(starts),
                "transitions": len(transitions),
                "unique_commands": len({row["command"] for row in starts}),
                "task_episodes": dict(Counter(COMMANDS[row["command"]][0] for row in starts)),
                "task_transitions": dict(Counter(
                    COMMANDS[row["command"]][0] for row in transitions
                )),
                "actions": dict(Counter(Actions(row["action"]).name for row in transitions)),
            }
            metadata["transitions"] += len(transitions)

        (staging_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging_dir.rename(output_dir)

    return metadata


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Generate expert trajectories for Mini Physical AI.")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="New directory for the dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--transitions", type=int, default=DEFAULT_TRANSITIONS,
        help="Minimum total number of transitions (default: %(default)s).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for collection and layout splitting (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    try:
        metadata = generate_dataset(args.output_dir, args.transitions, args.seed)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))

    for split, counts in metadata["splits"].items():
        print(
            f"{split}: {counts['layouts']} layouts, {counts['episodes']} episodes, "
            f"{counts['transitions']} transitions"
        )
    print(f"Saved {metadata['transitions']} transitions to {args.output_dir}.")


if __name__ == "__main__":
    main()
