import argparse
from importlib import import_module

COMMANDS = {
    "demo": ("demo", "Replay BFS expert demonstrations."),
    "generate-expert": ("generate_expert", "Generate expert trajectories and split the layouts."),
    "generate-wm-data": ("generate_wm_data", "Collect scene labels and candidate-action outcomes."),
    "train-vla": ("train_vla", "Train the vision-language-action policy."),
    "evaluate-vla": ("evaluate_vla", "Evaluate a VLA checkpoint."),
    "train-wm": ("train_wm", "Train the World Model perception and dynamics networks."),
    "evaluate-wm": ("evaluate_wm", "Evaluate a World Model and its planner."),
    "train-wam": ("train_wam", "Train the joint state and action forecast model."),
    "evaluate-wam": ("evaluate_wam", "Evaluate a WAM checkpoint."),
}


def main(argv: list[str] | None = None):
    command_help = "\n".join(f"  {name:<18} {description}" for name, (_, description) in COMMANDS.items())
    parser = argparse.ArgumentParser(
        prog="python -m mini_physical_ai",
        description="Run MiniGrid experiments.",
        epilog=f"Commands\n{command_help}\n\nRun a command with --help to see its options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", metavar="COMMAND", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    module_name, _ = COMMANDS[args.command]
    module = import_module(f".cli.{module_name}", package=__package__)
    module.main(args.arguments, prog=f"{parser.prog} {args.command}")


if __name__ == "__main__":
    main()
