from collections import deque

import numpy as np
import torch
from minigrid.core.actions import Actions

from mini_physical_ai.envs.grid_world import COMMANDS, GO_TO, NUM_ACTIONS, PICK_UP
from mini_physical_ai.datasets.expert import channels_first
from mini_physical_ai.models.wm_state import (
    EMPTY,
    OBJECT_IDS,
    Effect,
    Scene,
    apply_effect,
    dynamics_features,
    front_index,
)
from mini_physical_ai.models.world_model import WorldModel


def first_planned_action(scene: Scene, command: str, effects: dict[tuple[int, int, int], Effect]) -> int | None:
    verb, color, kind = COMMANDS[command]
    target = OBJECT_IDS[color, kind]
    queue = deque([(scene, None)])
    visited = {scene}

    while queue:
        current, first = queue.popleft()
        for action in range(NUM_ACTIONS):
            predicted = apply_effect(current, effects[dynamics_features(current, action)])
            if predicted in visited:
                continue

            if predicted.carrying not in (EMPTY, target) or (verb == GO_TO and predicted.carrying != EMPTY):
                continue
            if verb == GO_TO:
                front = front_index(predicted.position, predicted.heading)
                success = front is not None and predicted.tiles[front] == target
            elif verb == PICK_UP:
                success = predicted.carrying == target
            else:
                success = predicted.tiles[predicted.destination] == target and predicted.carrying == EMPTY

            initial_action = action if first is None else first
            if success:
                return initial_action
            if current.carrying != EMPTY and predicted.carrying == EMPTY:
                continue
            visited.add(predicted)
            queue.append((predicted, initial_action))
    return None


class WorldModelPolicy:
    def __init__(self, model: WorldModel, device: torch.device):
        self.model = model.eval()
        self.device = device
        self.fallback_decisions = 0
        with torch.inference_mode():
            self.effects = model.dynamics.prediction_table(device)

    @torch.inference_mode()
    def choose_actions(self, images: list[np.ndarray], commands: list[str]) -> list[int]:
        batch = channels_first(np.stack(images)).to(self.device)
        scenes = self.model.perception.decode(batch)
        actions = []
        for scene, command in zip(scenes, commands):
            action = first_planned_action(scene, command, self.effects)
            if action is None:
                self.fallback_decisions += 1
                action = int(Actions.left)
            actions.append(action)
        return actions
