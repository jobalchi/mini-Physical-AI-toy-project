from collections import deque

from minigrid.core.actions import Actions

from mini_physical_ai.envs.grid_world import MOVE, PICK_UP, MiniPhysicalEnv, front_cell

SearchState = tuple[int, int, int, bool]


def plan_expert(env: MiniPhysicalEnv) -> list[Actions]:
    """Find the fewest primitive actions required to finish the current mission."""
    carrying_target = env.verb == MOVE and env.carrying is env.target
    start = (*env.agent_pos, env.agent_dir, carrying_target)
    queue = deque([start])
    parents: dict[SearchState, tuple[SearchState, Actions] | None] = {start: None}

    while queue:
        state = queue.popleft()
        x, y, heading, carrying_target = state
        ahead = front_cell((x, y), heading)
        if carrying_target and ahead == env.dropoff_position:
            final_action = Actions.drop
            break

        can_pick_up_target = not carrying_target and ahead == env.target_position
        if can_pick_up_target and env.verb != MOVE:
            final_action = Actions.pickup if env.verb == PICK_UP else None
            break

        neighbors = [
            ((x, y, (heading - 1) % 4, carrying_target), Actions.left),
            ((x, y, (heading + 1) % 4, carrying_target), Actions.right),
        ]
        cell = env.grid.get(*ahead)
        if cell is None or cell.can_overlap() or (carrying_target and cell is env.target):
            neighbors.append(((*ahead, heading, carrying_target), Actions.forward))
        if can_pick_up_target:
            neighbors.append(((x, y, heading, True), Actions.pickup))

        for next_state, action in neighbors:
            if next_state not in parents:
                parents[next_state] = (state, action)
                queue.append(next_state)
    else:
        raise RuntimeError(f"No expert path for {env.mission!r}")

    actions = [final_action] if final_action is not None else []
    while (edge := parents[state]) is not None:
        state, action = edge
        actions.append(action)
    actions.reverse()
    return actions
