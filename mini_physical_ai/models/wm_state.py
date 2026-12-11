from dataclasses import dataclass
from itertools import product

from mini_physical_ai.envs.grid_world import COLORS, GRID_SIZE, OBJECT_TYPES, MiniPhysicalEnv, front_cell

EMPTY, WALL = 0, 1
OBJECT_IDS = {target: index for index, target in enumerate(product(COLORS, OBJECT_TYPES), start=2)}
TILE_CLASSES = len(OBJECT_IDS) + 2
BOARD_CELLS = GRID_SIZE**2
NO_AGENT = 4
TURN_DELTAS = (0, -1, 1)
UNCHANGED, PICKED_UP, DROPPED = range(3)
Effect = tuple[int, int, int]


@dataclass(frozen=True)
class Scene:
    tiles: tuple[int, ...]
    position: int
    heading: int
    carrying: int
    destination: int


def cell_index(position: tuple[int, int]) -> int:
    x, y = position
    return int(y) * GRID_SIZE + int(x)


def front_index(position: int, heading: int) -> int | None:
    y, x = divmod(position, GRID_SIZE)
    x, y = front_cell((x, y), heading)
    if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
        return cell_index((x, y))
    return None


def capture_scene(env: MiniPhysicalEnv) -> Scene:
    """Read simulator labels for dataset collection."""
    tiles = []
    for y, x in product(range(GRID_SIZE), repeat=2):
        obj = env.grid.get(x, y)
        if obj is None:
            tiles.append(EMPTY)
        elif obj.type == "wall":
            tiles.append(WALL)
        else:
            tiles.append(OBJECT_IDS[obj.color, obj.type])

    carried = env.carrying
    carrying = EMPTY if carried is None else OBJECT_IDS[carried.color, carried.type]
    return Scene(tuple(tiles), cell_index(env.agent_pos), env.agent_dir, carrying,
                 cell_index(env.dropoff_position))


def dynamics_features(scene: Scene, action: int) -> tuple[int, int, int]:
    front = front_index(scene.position, scene.heading)
    tile = WALL if front is None else scene.tiles[front]
    front_kind = min(tile, 2)
    return action, front_kind, int(scene.carrying != EMPTY)


def scene_effect(before: Scene, after: Scene) -> Effect:
    turn = (after.heading - before.heading + 2) % 4 - 2
    moved = int(before.position != after.position)
    transfer = UNCHANGED
    if after.carrying != before.carrying:
        transfer = PICKED_UP if after.carrying != EMPTY else DROPPED
    return TURN_DELTAS.index(turn), moved, transfer


def apply_effect(scene: Scene, effect: Effect) -> Scene:
    """Decode a predicted relative change into the next scene."""
    turn, moved, transfer = effect
    front = front_index(scene.position, scene.heading)
    position = front if moved and front is not None else scene.position
    heading = (scene.heading + TURN_DELTAS[turn]) % 4
    tiles, carrying = scene.tiles, scene.carrying
    if transfer != UNCHANGED and front is not None:
        updated = list(tiles)
        if transfer == PICKED_UP:
            carrying, updated[front] = tiles[front], EMPTY
        else:
            carrying, updated[front] = EMPTY, carrying
        tiles = tuple(updated)
    return Scene(tiles, position, heading, carrying, scene.destination)
