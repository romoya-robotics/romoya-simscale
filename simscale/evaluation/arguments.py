"""Shared rollout arguments for the evaluation launcher and worker."""

from argparse import ArgumentParser, Namespace

from simscale.configs.schema import VALID_OBSERVATION_MODALITIES


def parse_rollout_args(
    parser: ArgumentParser, *, worker: bool = False,
) -> tuple[Namespace, list[str]]:
    args = parser.parse_args()
    sizes = ("camera_width", "camera_height", "image_downsample_factor")
    for name in ("episodes", "num_envs", "timeout_steps", *sizes):
        value = getattr(args, name)
        if value is not None and value <= 0:
            flag = name if worker and name in sizes else name.replace("_", "-")
            parser.error(f"--{flag} must be positive, got {value}")
    if not 0 <= args.seed < 2**32:
        parser.error(f"--seed must be in [0, 4294967295], got {args.seed}")
    observations: str = args.observations
    modalities = [part.strip() for part in observations.split(",")]
    for name in modalities:
        if name not in VALID_OBSERVATION_MODALITIES:
            parser.error(f"Invalid --observations entry {name!r}. "
                         f"Choose from {VALID_OBSERVATION_MODALITIES}")
    return args, modalities
