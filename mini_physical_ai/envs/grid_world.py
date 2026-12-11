from hashlib import sha256
from itertools import product

import numpy as np
from gymnasium import spaces
from minigrid.core.actions import Actions
from minigrid.core.constants import COLORS as MINIGRID_COLORS
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball, Box, Wall
from minigrid.minigrid_env import MiniGridEnv

GRID_SIZE = 7
TILE_SIZE = 8
NUM_ACTIONS = Actions.drop + 1
GO_TO = "Go to"
PICK_UP = "Pick up"
MOVE = "Move"
DROPOFF_COLOR = "green"
VERBS = (GO_TO, PICK_UP, MOVE)
COLORS = ("red", "blue", "green", "yellow")
OBJECT_TYPES = {"ball": Ball, "box": Box}
Position = tuple[int, int]


def format_command(verb: str, color: str, object_type: str) -> str:
    subject = f"{verb} the {color} {object_type}"
    if verb == MOVE:
        return f"{subject} to the {DROPOFF_COLOR} area."
    return f"{subject}."


COMMANDS = {
    format_command(*parts): parts for parts in product(VERBS, COLORS, OBJECT_TYPES)
}


def front_cell(position: Position, direction: int) -> Position:
    dx, dy = DIR_TO_VEC[direction]
    x, y = position
    return x + int(dx), y + int(dy)


class MiniPhysicalEnv(MiniGridEnv):
    """Follow one templated command in a fully observable 7×7 board."""

    def __init__(self, max_steps: int = 64):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        mission_space = MissionSpace(
            lambda command: command,
            ordered_placeholders=[list(COMMANDS)],
        )
        super().__init__(
            mission_space=mission_space,
            grid_size=GRID_SIZE,
            max_steps=max_steps,
            tile_size=TILE_SIZE,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space.spaces["image"] = spaces.Box(
            0, 255, ((GRID_SIZE + 1) * TILE_SIZE, GRID_SIZE * TILE_SIZE, 3), np.uint8
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        command = (options or {}).get("command")
        if command is not None and command not in COMMANDS:
            raise ValueError(f"Unsupported command: {command!r}")
        self.requested_command = command
        return super().reset(seed=seed, options=options)

    def _gen_grid(self, width: int, height: int):
        # Both demo targets appear with same-color and same-type distractors.
        objects = list(product(("red", "blue"), OBJECT_TYPES))
        extra_color = self.np_random.choice(("green", "yellow"))
        extra_type = self.np_random.choice(tuple(OBJECT_TYPES))
        objects.append((extra_color, extra_type))

        cells = list(product(range(1, width - 1), range(1, height - 1)))
        for _ in range(100):
            indices = self.np_random.choice(len(cells), 3 + len(objects), replace=False)
            start, wall_a, wall_b, *object_cells = [cells[index] for index in indices]
            free_cells = set(cells) - {wall_a, wall_b, *object_cells}
            reachable = {start}
            pending = [start]
            while pending:
                position = pending.pop()
                for direction in range(4):
                    neighbor = front_cell(position, direction)
                    if neighbor in free_cells and neighbor not in reachable:
                        reachable.add(neighbor)
                        pending.append(neighbor)

            if all(
                any(front_cell(position, direction) in reachable for direction in range(4))
                for position in object_cells
            ):
                break
        else:
            raise RuntimeError("Could not generate a layout with reachable targets")

        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        for wall in (wall_a, wall_b):
            self.put_obj(Wall(), *wall)
        self.agent_pos = start
        directions = [
            direction for direction in range(4)
            if front_cell(start, direction) not in object_cells
        ]
        self.agent_dir = int(self.np_random.choice(directions))
        dropoff_cells = sorted(reachable - {start})
        self.dropoff_position = dropoff_cells[self.np_random.integers(len(dropoff_cells))]

        positions = dict(zip(objects, object_cells))
        for (color, object_type), position in positions.items():
            self.put_obj(OBJECT_TYPES[object_type](color), *position)

        if self.requested_command is None:
            verb = self.np_random.choice(VERBS)
            color, object_type = objects[self.np_random.integers(len(objects))]
            self.mission = format_command(verb, color, object_type)
        else:
            self.mission = self.requested_command

        self.verb, color, object_type = COMMANDS[self.mission]
        if (color, object_type) not in positions:
            raise ValueError(f"Target from {self.mission!r} is absent from this layout")
        self.target_position = positions[color, object_type]
        self.target = self.grid.get(*self.target_position)

    def hash(self, size: int = 16) -> str:
        state = (super().hash(size=64), self.dropoff_position)
        return sha256(repr(state).encode()).hexdigest()[:size]

    def gen_obs(self) -> dict:
        board = self.grid.render(TILE_SIZE, self.agent_pos, self.agent_dir)
        # Paint the destination over the floor so the standard drop can place an object there.
        x, y = self.dropoff_position
        tile = board[y * TILE_SIZE : (y + 1) * TILE_SIZE, x * TILE_SIZE : (x + 1) * TILE_SIZE]
        color = MINIGRID_COLORS[DROPOFF_COLOR]
        tile[[0, -1], :] = color
        tile[:, [0, -1]] = color

        inventory = np.zeros((TILE_SIZE, board.shape[1], 3), dtype=np.uint8)
        inventory[:, :TILE_SIZE] = Grid.render_tile(self.carrying, tile_size=TILE_SIZE)
        return {
            "image": np.concatenate((board, inventory)),
            "direction": self.agent_dir,
            "mission": self.mission,
        }

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Unsupported action: {action!r}")

        carried_before = self.carrying
        observation, _, _, truncated, _ = super().step(action)
        finished_interaction = self.carrying is not None
        if self.verb == GO_TO:
            success = (
                tuple(self.front_pos) == self.target_position
                and self.grid.get(*self.target_position) is self.target
            )
        elif self.verb == PICK_UP:
            success = self.carrying is self.target
        else:
            dropped = carried_before is not None and self.carrying is None
            success = dropped and self.grid.get(*self.dropoff_position) is self.target
            picked_wrong_object = self.carrying is not None and self.carrying is not self.target
            finished_interaction = dropped or picked_wrong_object

        terminated = success or finished_interaction
        return observation, float(success), terminated, truncated and not terminated, {
            "is_success": success,
        }
