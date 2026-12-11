import argparse
from pathlib import Path

from mini_physical_ai.envs.demonstrations import replay_expert, save_transitions
from mini_physical_ai.envs.grid_world import MiniPhysicalEnv

DEMO_COMMANDS = (
    "Go to the red ball.",
    "Pick up the blue box.",
    "Move the red ball to the green area.",
)


def main(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(prog=prog, description="Replay BFS expert demonstrations in MiniGrid.")
    parser.add_argument("--seed", type=int, default=0, help="Initial layout seed.")
    parser.add_argument("--command", help="Run a single command. The default runs all demos.")
    parser.add_argument("--output", type=Path, help="Save transitions to a new .npz file.")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    commands = (args.command,) if args.command is not None else DEMO_COMMANDS
    env = MiniPhysicalEnv()
    transitions = []
    try:
        for episode_id, command in enumerate(commands):
            plan, episode = replay_expert(env, args.seed, command, episode_id)
            actions = " → ".join(action.name for action in plan)
            print(f"{command} Succeeded in {len(plan)} steps (layout {episode[0]['layout_id']}).")
            print(f"  {actions}")
            transitions.extend(episode)

        if args.output is not None:
            save_transitions(args.output, transitions)
            print(f"Saved {len(transitions)} transitions to {args.output}.")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    finally:
        env.close()


if __name__ == "__main__":
    main()
