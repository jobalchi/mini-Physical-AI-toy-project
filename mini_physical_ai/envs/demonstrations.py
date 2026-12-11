from pathlib import Path

import numpy as np

from mini_physical_ai.envs.expert import plan_expert
from mini_physical_ai.envs.grid_world import MiniPhysicalEnv


def replay_expert(env: MiniPhysicalEnv, seed: int, command: str, episode_id: int):
    observation, _ = env.reset(seed=seed, options={"command": command})
    layout_id = env.hash(size=32)
    plan = plan_expert(env)
    transitions = []

    for step_idx, action in enumerate(plan):
        next_observation, reward, terminated, truncated, info = env.step(action)
        transitions.append({
            "image": observation["image"],
            "command": command,
            "action": int(action),
            "next_image": next_observation["image"],
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "episode_id": episode_id,
            "step_idx": step_idx,
            "seed": seed,
            "layout_id": layout_id,
        })
        if terminated or truncated:
            if info["is_success"] and step_idx == len(plan) - 1:
                return plan, transitions
            break
        observation = next_observation

    raise RuntimeError(f"Expert replay did not finish as planned for {command!r}")


def save_transitions(output_path: Path, transitions: list[dict]) -> None:
    arrays = {
        key: np.stack([transition[key] for transition in transitions])
        for key in transitions[0]
    }
    with output_path.open("xb") as output:
        np.savez_compressed(output, **arrays)
