"""Console entry points declared by ``pyproject.toml``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config
from .evaluation import evaluate_checkpoint, evaluate_random
from .preflight import run_preflight
from .training import train


def main(argv: list[str] | None = None) -> int:
    """Route the unified CLI to the same focused commands exposed as scripts."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="arcade-rl",
        description="Run and inspect local ArcadeRL Studio experiments",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("evaluate", "preflight", "run", "serve", "train"),
        help="operation to run",
    )
    if not arguments or arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    command = arguments.pop(0)
    if command == "preflight":
        return main_preflight(arguments)
    if command == "train":
        return main_train(arguments)
    if command == "evaluate":
        return main_evaluate(arguments)
    if command == "run":
        return main_run(arguments)
    if command == "serve":
        from .web.app import main as main_serve

        return main_serve(arguments)
    parser.error(f"unknown command: {command}")
    return 2


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pong_baseline.toml"),
        help="path to a project TOML configuration",
    )


def main_preflight(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the local ArcadeRL Studio DQN environment"
    )
    _config_argument(parser)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    print(json.dumps(run_preflight(args.config, seed=args.seed), indent=2, sort_keys=True))
    return 0


def main_train(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an ArcadeRL Studio DQN experiment")
    _config_argument(parser)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="absolute bounded stop step (does not change the TOML config)",
    )
    args = parser.parse_args(argv)
    result = train(
        args.config,
        args.run_dir,
        device=args.device,
        max_steps=args.max_steps,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def main_run(argv: list[str] | None = None) -> int:
    """Run one canonical named profile through jobs, registry, and artifacts."""

    from .jobs import ACTIVE_STATUSES, ALLOWED_PROFILES, JobManager

    parser = argparse.ArgumentParser(
        description="Run a registered ArcadeRL Studio local product profile"
    )
    parser.add_argument("--profile", choices=sorted(ALLOWED_PROFILES), default="smoke_pipeline")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--checkpoint-id",
        default=None,
        help="registered checkpoint ID (required only for checkpoint_evaluate)",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="return after the subprocess starts instead of polling to terminal state",
    )
    args = parser.parse_args(argv)
    manager = JobManager(Path.cwd())
    state = manager.start(
        args.profile,
        run_id=args.run_id,
        checkpoint_id=args.checkpoint_id,
    )
    if not args.no_wait:
        while state["status"] in ACTIVE_STATUSES:
            time.sleep(0.1)
            state = manager.poll(state["run_id"])
    print(json.dumps(state, indent=2, sort_keys=True))
    return 0 if state["status"] in {"running", "complete"} else 1


def main_evaluate(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ArcadeRL Studio DQN or random baseline")
    _config_argument(parser)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--random", action="store_true", help="evaluate random actions")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.random:
        if args.checkpoint is not None:
            parser.error("--random and --checkpoint are mutually exclusive")
        result = evaluate_random(config, episodes=args.episodes, seed=args.seed)
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required unless --random is set")
        result = evaluate_checkpoint(
            config,
            args.checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            device=args.device,
        )
    payload = json.dumps(result.to_dict(), indent=2, sort_keys=True)
    if args.output is not None:
        result.write_json(args.output)
    print(payload)
    return 0
