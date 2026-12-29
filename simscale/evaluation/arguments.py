"""Shared rollout arguments for the evaluation launcher and worker."""

from argparse import ArgumentParser, Namespace


def parse_rollout_args(parser: ArgumentParser) -> tuple[Namespace, list[str]]:
    args = parser.parse_args()
    for name in ("episodes", "num_envs", "timeout_steps"):
        value = getattr(args, name)
        if value <= 0:
            flag = name.replace("_", "-")
            parser.error(f"--{flag} must be positive, got {value}")
    observations: str = args.observations
    modalities = [part.strip() for part in observations.split(",")]
    if not all(modalities):
        parser.error(f"--observations has an empty entry: {observations!r}")
    return args, modalities
