from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from mini_physical_ai.envs.grid_world import COMMANDS, GO_TO, PICK_UP, MiniPhysicalEnv, format_command
from mini_physical_ai.datasets.expert import RolloutCase, channels_first
from mini_physical_ai.models.language import WordTokenizer


@dataclass(frozen=True)
class RolloutResult:
    success: bool
    truncated: bool
    steps: int


@torch.inference_mode()
def run_rollouts(
    model: torch.nn.Module,
    tokenizer: WordTokenizer,
    cases: list[RolloutCase],
    device: torch.device,
) -> list[RolloutResult]:
    if not cases:
        return []

    model.eval()
    tokens = tokenizer.batch_encode(case.command for case in cases).to(device)

    def choose_actions(images: list[np.ndarray], running: list[int]) -> list[int]:
        image_batch = channels_first(np.stack(images)).to(device)
        return model(image_batch, tokens[running]).argmax(dim=1).tolist()

    return run_policy_rollouts(cases, choose_actions)


def run_policy_rollouts(
    cases: list[RolloutCase],
    choose_actions: Callable[[list[np.ndarray], list[int]], list[int]],
) -> list[RolloutResult]:
    envs = [MiniPhysicalEnv() for _ in cases]
    completed = {}

    try:
        images = []
        for env, case in zip(envs, cases):
            observation, _ = env.reset(seed=case.seed, options={"command": case.command})
            if env.hash(size=32) != case.layout_id:
                raise ValueError(f"Could not reproduce layout {case.layout_id} from seed {case.seed}.")
            images.append(observation["image"])

        running = list(range(len(cases)))
        step = 0
        while running:
            step += 1
            actions = choose_actions(images, running)
            next_running = []
            images = []
            for index, action in zip(running, actions):
                observation, _, terminated, truncated, info = envs[index].step(action)
                if terminated or truncated:
                    completed[index] = RolloutResult(info["is_success"], truncated, step)
                else:
                    next_running.append(index)
                    images.append(observation["image"])
            running = next_running
    finally:
        for env in envs:
            env.close()

    return [completed[index] for index in range(len(cases))]


def rollout_summary(results: list[RolloutResult]) -> dict:
    successes = sum(result.success for result in results)
    timeouts = sum(result.truncated for result in results)
    return {
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results),
        "timeouts": timeouts,
        "task_failures": len(results) - successes - timeouts,
    }


def summarize_rollouts(cases: list[RolloutCase], results: list[RolloutResult]) -> dict:
    by_task = defaultdict(list)
    for case, result in zip(cases, results):
        by_task[COMMANDS[case.command][0]].append(result)
    return {
        **rollout_summary(results),
        "by_task": {task: rollout_summary(group) for task, group in by_task.items()},
    }


def pickup_command_pairs(cases: list[RolloutCase]) -> list[RolloutCase]:
    """Build adjacent pairs of pickup commands for distinct targets on the same board."""
    layouts = defaultdict(dict)
    for case in cases:
        layouts[case.layout_id][COMMANDS[case.command][0]] = case

    pairs = []
    for group in layouts.values():
        if PICK_UP not in group or GO_TO not in group:
            continue
        original, reference = group[PICK_UP], group[GO_TO]
        alternate = format_command(PICK_UP, *COMMANDS[reference.command][1:])
        if alternate != original.command:
            pairs.extend((original, RolloutCase(original.seed, alternate, original.layout_id)))
    return pairs


def summarize_pickup_pairs(results: list[RolloutResult]) -> dict:
    count = len(results) // 2
    both = sum(first.success and second.success for first, second in zip(results[::2], results[1::2]))
    return {"pairs": count, "both_succeeded": both, "both_success_rate": both / count}
