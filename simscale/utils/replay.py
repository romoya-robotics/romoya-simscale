"""Replay recorded states and actions, export observations and resume saved episodes."""

import json
import logging
import os
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import torch


def disable_replay_hdf5_recording(env):
    """Leave LeRobot as the only recorder, including for Mimic environments.

    Mimic's HDF5 recorder ignores the manual recording flag when datagen_config
    exists. Retaining it would buffer a second copy of every RGB frame.
    """
    from isaaclab.managers import RecorderManager

    recorder_cfg = getattr(env.recorder_manager, "cfg", None)
    if recorder_cfg is None:
        # RecorderManager(None, env) returns before creating its cfg member.
        env.cfg.recorders = None
        return
    recorder_cfg.export_in_close = False
    env.recorder_manager.close()
    env.cfg.recorders = None
    env.recorder_manager = RecorderManager(None, env)


def restore_action_initial_state(scene, state, env_ids):
    """Restore the complete physical state before an action-only rollout.

    A pose-only restore retains velocities from reset/settling, which gives
    objects an unintended impulse on the next physics step. Measured joint
    velocities belong in the physical state, not in the velocity targets of
    the position controller.
    """
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=scene.device)
    scene.reset_to(state, env_ids, is_relative=False)
    for name, articulation in scene.articulations.items():
        if name in state.get("articulation", {}):
            articulation.actuators.target_command.set_velocity_index(
                value=torch.zeros_like(state["articulation"][name]["joint_velocity"]),
                env_ids=env_ids,
            )
    scene.write_data_to_sim()


def manual_signal_names(subtask_configs: Mapping[str, Sequence[object]]) -> dict[str, list[str]]:
    """Prompt once per signal, placing source references before each boundary."""
    fields = (
        "source_start_signal",
        "dynamic_forward_start_search_start_signal",
        "dynamic_forward_start_search_end_signal",
        "nearest_higher_start_search_end_signal",
        "source_target_signal",
        "subtask_term_signal",
    )
    seen: set[str] = set()
    prompts: dict[str, list[str]] = {}
    for arm, subtasks in subtask_configs.items():
        prompts[arm] = []
        for subtask in subtasks:
            for field in fields:
                name = getattr(subtask, field, None)
                if name is not None and name not in seen:
                    prompts[arm].append(name)
                    seen.add(name)
    return prompts


def manual_signals(
    subtask_configs: Mapping[str, Sequence[Any]], marks: Mapping[str, int], steps: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Check each arm's boundaries before building per-action signal flags."""
    for arm, subtasks in subtask_configs.items():
        for index, subtask in enumerate(subtasks):
            last_start = len(steps) - (len(subtasks) - index)
            if index == 0:
                low, high = getattr(subtask, "first_subtask_start_offset_range", (0, 0))
                if not 0 <= low <= high <= last_start:
                    raise ValueError(f"{arm} first start {low}..{high} must fit 0..{last_start}")
            limits = (("source_start_signal", last_start), ("source_target_signal", len(steps) - 1))
            for field, limit in limits:
                signal = getattr(subtask, field, None)
                if signal is not None:
                    offset = getattr(subtask, f"{field}_offset_steps", 0)
                    if not 0 <= marks[signal] + offset <= limit:
                        raise ValueError(f"{arm} {signal}={marks[signal]}{offset:+} must fit 0..{limit}")
            if index == len(subtasks) - 1:
                break
            name = subtask.subtask_term_signal
            frame = marks[name]
            if frame <= 0:
                raise ValueError(f"{arm} needs a rising edge after frame 0 for {name}={frame}")
            following = subtasks[index + 1]
            final = index + 1 == len(subtasks) - 1
            next_name = "episode end" if final else following.subtask_term_signal
            next_frame = len(steps) - 1 if final else marks[next_name]
            gap = max(0, subtask.subtask_term_offset_range[1] - following.subtask_term_offset_range[0])
            if frame + gap >= next_frame:
                raise ValueError(
                    f"{arm} requires {name}={frame} before {next_name}={next_frame}. "
                    f"Minimum gap in frames: {gap + 1}"
                )
    return {name: steps >= frame for name, frame in marks.items()}


def _same_state(initial: object, first: object) -> bool:
    if isinstance(initial, dict) and isinstance(first, dict):
        return initial.keys() == first.keys() and all(
            _same_state(value, first[key]) for key, value in initial.items()
        )
    if isinstance(initial, torch.Tensor) and isinstance(first, torch.Tensor):
        return torch.equal(initial, first)
    return isinstance(initial, (int, float)) and isinstance(first, (int, float)) and initial == first


class ReplayTimeline:
    """Align a source episode's simulator states with its policy actions.

    Isaac Lab normally records a post-step state. Some collection tools store
    pre-step states, sometimes including one extra terminal state. The saved
    arm and finger readings help resolve timing when the counts match.
    Timing is resolved per episode because one HDF5 can contain both layouts.
    """

    def __init__(self, episode: Any, *, episode_name: str = "unnamed") -> None:
        self.episode = episode
        self._initial = episode.get_initial_state()
        self.states_before_actions = False
        obs = episode.data.get("obs", {})
        arms = episode.data.get("states", {}).get("articulation", {})
        count = len(episode.data["actions"])
        if not count or "states" not in episode.data:
            return
        if episode.get_state(count) is not None:
            self.states_before_actions = episode.get_state(count + 1) is None
            return
        if not obs or not arms:
            return
        actions = episode.data["actions"]
        initial_arms = (self._initial or {}).get("articulation", {})
        corrected = {}
        arm_pairs, fingers = [], []
        for side in ("left", "right"):
            joints = obs.get(f"{side}_arm_joint_pos")
            states = arms.get(f"{side}_arm", {}).get("joint_position")
            if states is None or states.ndim != 2 or len(states) != count:
                continue
            name = f"{side}_arm"
            reset = initial_arms.get(name, {}).get("joint_position")
            finger = obs.get(f"{side}_gripper_state")
            channels = []
            if joints is not None and joints.shape[:1] == (count,) and 0 < joints.numel() <= states.numel():
                width = joints.numel() // count
                channels.append((arm_pairs, joints.reshape(count, width), slice(width)))
            elif isinstance(actions, torch.Tensor) and actions.ndim == 2 and actions.shape[1] % 2 == 0:
                width = actions.shape[1] // 2 - 1
            else:
                continue
            if (finger is not None and finger.shape[:1] == (count,)
                    and finger.numel() == count and 0 < width < states.shape[1]):
                channels.append((fingers, finger.reshape(count, 1), slice(width, width + 1)))
            for group, observed, columns in channels:
                group.append((observed, states[:, columns]))
                if reset is None or reset.ndim != 2 or len(reset) != 1 or reset.shape[1] < columns.stop:
                    continue
                if not torch.equal(observed[:1], reset[:, columns]):
                    if name not in corrected:
                        corrected[name] = dict(initial_arms[name], joint_position=reset.clone())
                    corrected[name]["joint_position"][:, columns] = observed[:1]

        logger = logging.getLogger(__name__)
        pairs = arm_pairs + fingers
        for group in (arm_pairs, fingers):
            if not all(torch.equal(q, s) for q, s in group):
                if corrected and all(torch.equal(q[1:], s[:-1]) for q, s in pairs) and any(
                    not torch.equal(q[1:], s[1:]) for q, s in pairs
                ):
                    self._initial = dict(self._initial, articulation=initial_arms | corrected)
                    logger.warning("Reconstructed initial joint positions for %s", episode_name)
                return
            if not all(torch.equal(q[1:], s[:-1]) for q, s in group):
                self.states_before_actions = True
                return
        if corrected:
            self.states_before_actions = True
        elif pairs and count > 1 and _same_state(self._initial, episode.get_state(0)):
            logger.warning("Replay timing is ambiguous for %s. Assuming pre-step states.", episode_name)
            self.states_before_actions = True

    def before_action(self, index: int) -> dict[str, Any]:
        """Return the complete simulator state before action index."""
        if not self.states_before_actions and index == 0:
            state = self._initial
        else:
            state = self.episode.get_state(index if self.states_before_actions else index - 1)
        if state is None:
            raise ValueError(f"Missing recorded state before action {index}")
        return state

    def after_action(self, index: int) -> dict[str, Any] | None:
        """Return the expected result state, or None for an unsaved terminal state."""
        return self.episode.get_state(index + int(self.states_before_actions))

    def steps(self, mode: str = "state") -> Iterator[tuple[dict[str, Any] | None, torch.Tensor]]:
        """Yield the initial or per-frame restore and every source action in order."""
        if mode not in ("state", "action"):
            raise ValueError(f"Unknown replay mode: {mode}")
        for index, action in enumerate(self.episode.data["actions"]):
            state = self.before_action(index) if index == 0 or mode == "state" else None
            yield state, action


PROPRIOCEPTION_TERMS = (
    "left_arm_joint_pos", "left_gripper_state", "right_arm_joint_pos", "right_gripper_state",
)


def recorded_observations(observations, episodes, slots, step):
    """Pair fresh images with source proprioception where it was recorded.

    Preserve the live simulator buffer and use its observations for missing
    terms. Batched replay may have inactive slots as shorter episodes finish.
    """
    policy = observations["policy"].copy()
    for key in PROPRIOCEPTION_TERMS:
        if key not in policy:
            continue
        values = policy[key].clone()
        for slot in slots:
            saved = episodes[slot].data.get("obs", {}).get(key)
            if saved is not None:
                values[slot] = saved[step].reshape_as(values[slot]).to(values)
        policy[key] = values
    return {**observations, "policy": policy}


def refresh_replay_observations(env, cameras, env_ids, num_renders=1):
    """Refresh cached observations after a state teleport, without physics.

    Reset only camera caches: refreshing all sensors here would discard the
    contact forces needed by grasp detection. Rendering alone does not invalidate
    camera tensors, and sim.forward() alone does not render or update obs_buf.
    """
    env.sim.forward()
    for camera in cameras:
        camera.reset(env_ids)
    if cameras:
        for _ in range(num_renders):
            env.sim.render()
        for camera in cameras:
            camera.update(0.0, force_recompute=True)
    env.obs_buf = env.observation_manager.compute(update_history=False)


def stack_replay_states(states: Sequence[dict], device: str) -> dict:
    """Combine single-episode states along the environment dimension.

    Args:
        states (Sequence[dict]): Nonempty, identically structured simulator states;
            tensor leaves must have a leading singleton environment dimension.
        device (str): Device receiving the combined state tensors.

    Returns:
        dict: Combined state with one leading row per input episode.
    """
    if not states:
        raise ValueError("Cannot combine an empty replay state batch")

    def combine(values, path):
        first = values[0]
        if isinstance(first, dict):
            if any(not isinstance(value, dict) or value.keys() != first.keys() for value in values):
                raise ValueError(f"Replay state structures differ at {path}")
            return {key: combine([value[key] for value in values], f"{path}/{key}") for key in first}
        if any(not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != 1
               or value.shape[1:] != first.shape[1:] for value in values):
            raise ValueError(f"Replay state leaves must have compatible singleton rows at {path}")
        return torch.cat(values, dim=0).to(device)

    return combine(states, "state")


def _require_private_manifest(path: Path) -> None:
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f"Replay source manifest is linked: {path}")
    try:
        saved = path.lstat()
    except FileNotFoundError:
        return
    _check_manifest_file(path, saved)


def _check_manifest_file(path: Path, saved: os.stat_result) -> None:
    if not stat.S_ISREG(saved.st_mode) or saved.st_nlink != 1:
        raise ValueError(f"Replay source manifest must be a private regular file: {path}")


def _open_replay_manifest(path: Path, *, append: bool) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    _require_private_manifest(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    if append:
        flags |= os.O_APPEND
    descriptor = os.open(path, flags, 0o666)
    try:
        _check_manifest_file(path, os.fstat(descriptor))
        if not append:
            os.ftruncate(descriptor, 0)
        return os.fdopen(descriptor, "a" if append else "w", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise


def replay_state_batches(
    env: Any,
    simulation_app: Any,
    dataset: Any,
    episode_names: Sequence[str],
    episode_ids: Sequence[int],
    cameras: Sequence[Any],
    restore_scene: Callable[..., Any],
    *,
    seed: int = 0,
    max_steps: int | None = None,
    max_pending_images: int = 240,
    max_pending_video_encodes: int = 1,
    manifest_path: Path,
) -> int:
    """Render independent episodes together without advancing physics.

    Episodes run in fixed batches, with each slot omitted from recording when
    its episode ends. Saves follow input order, including a partial final batch.
    Source states remain on CPU until their current frame is needed. Appearance
    resets happen once per batch; a shared dome light is common to every slot.

    Args:
        env (Any): Replay environment; ``num_envs`` determines batch capacity.
        simulation_app (Any): Isaac application providing shutdown status.
        dataset (Any): Open HDF5 handler exposing ``load_episode``.
        episode_names (Sequence[str]): HDF5 episode names indexed by episode ID.
        episode_ids (Sequence[int]): Requested input episode order.
        cameras (Sequence[Any]): Camera sensors refreshed after state restoration.
        restore_scene (Callable): Pose-restoration function accepting ``is_relative``.
        seed (int): Base appearance-reset seed, offset by each batch's first input ID.
        max_steps (int | None): Optional per-episode frame limit for short replay tests.
        max_pending_images (int): Shared PNG-writer queue threshold.
        max_pending_video_encodes (int): Pending episode-encoding limit.
        manifest_path (Path): JSONL mapping saved episodes to source IDs and frame counts.

    Returns:
        int: Number of saved episodes.
    """
    recorder = env.lerobot_recorder
    if recorder.episode_count and len(episode_ids) == 0:
        _require_private_manifest(manifest_path)
        return 0
    saved = 0
    with torch.inference_mode(), _open_replay_manifest(
        manifest_path, append=bool(recorder.episode_count)
    ) as manifest:
        for begin in range(0, len(episode_ids), env.num_envs):
            selected = list(episode_ids[begin:begin + env.num_envs])
            episodes = [dataset.load_episode(episode_names[index], "cpu") for index in selected]
            if any(episode is None for episode in episodes):
                raise ValueError("A requested replay episode could not be loaded")
            lengths = [len(episode.data["actions"]) for episode in episodes]
            if max_steps is not None:
                lengths = [min(count, max_steps) for count in lengths]
            discard = recorder._discard_first_n_frames + recorder._discard_last_n_frames
            if any(count <= discard for count in lengths):
                raise ValueError("Every replay episode must retain frames after trimming")
            timelines = [
                ReplayTimeline(episode, episode_name=episode_names[source_id])
                for episode, source_id in zip(episodes, selected, strict=True)
            ]

            env.reset(seed=seed + selected[0], warm_up=False)
            recorder._recording_active = False
            env._recording_active = False
            slots = list(range(len(episodes)))
            recorder.start_streamed_replay_batch(slots)
            actions = torch.zeros((env.num_envs, episodes[0].data["actions"].shape[-1]), device=env.device)
            print(f"[INFO] Replay batch source IDs {selected}, lengths {lengths}", flush=True)

            for step in range(max(lengths)):
                if not simulation_app.is_running():
                    raise RuntimeError("Replay interrupted before all episodes were saved")
                active = [slot for slot, count in enumerate(lengths) if step < count]
                env_ids = torch.tensor(active, device=env.device, dtype=torch.long)
                states = [timelines[slot].before_action(step) for slot in active]
                state = stack_replay_states(states, env.device)
                restore_scene(env.scene, state, env_ids, is_relative=True)
                refresh_replay_observations(env, cameras, env_ids, num_renders=4 if step == 0 else 1)
                actions[env_ids] = torch.stack([episodes[slot].get_action(step) for slot in active]).to(env.device)
                frame = recorded_observations(env.obs_buf, episodes, active, step)
                recorder.record_frame(frame, actions, env_ids=active)
                # Bound aggregate RGB memory independently of replay batch size.
                if (step + 1) % max(1, 30 // len(slots)) == 0:
                    recorder.flush_replay_frames(wait_for_images=False, max_pending_images=max_pending_images)
                if (step + 1) % 100 == 0:
                    print(f"[INFO] Replay batch {begin // env.num_envs + 1}: step {step + 1}/{max(lengths)}", flush=True)

            for slot, source_id in enumerate(selected):
                output_id = recorder.episode_count
                recorder.save_streamed_replay_episode(max_pending_video_encodes, env_id=slot)
                manifest.write(json.dumps(dict(
                    episode_index=output_id, source_episode_id=source_id,
                    source_episode_name=episode_names[source_id], env_id=slot,
                    rendered_frames=lengths[slot], retained_frames=lengths[slot] - discard,
                )) + "\n")
                manifest.flush()
                saved += 1
    return saved


def validate_replay_prefix(root: Path, dataset: Any, names: list[str], ids: list[int],
                           count: int, first: int, last: int, max_steps: int | None = None) -> None:
    """Validate the saved replay prefix and restore a missing final manifest row or newline.

    Args:
        root (Path): Existing LeRobot dataset directory.
        dataset: Open IsaacLab HDF5 handler exposing ``load_episode``.
        names (list[str]): Source episode names in HDF5 order.
        ids (list[int]): Full requested source episode order, including saved episodes.
        count (int): Number of episodes committed to LeRobot metadata.
        first (int): Number of leading frames discarded during recording.
        last (int): Number of trailing frames discarded during recording.
        max_steps (int | None): Optional original replay frame cap.
    """
    import numpy as np
    import pyarrow.parquet as pq

    if count > len(ids):
        raise ValueError("Existing replay has more episodes than the requested source selection")
    manifest = root / "meta/replay_sources.jsonl"
    _require_private_manifest(manifest)
    contents = manifest.read_bytes() if manifest.exists() else b""
    rows = [json.loads(line.decode("utf-8")) for line in contents.splitlines()]
    needs_repair = len(rows) < count or not contents.endswith(b"\n")
    if len(rows) not in (count, max(0, count - 1)):
        raise ValueError("Replay source manifest does not match the committed episode prefix")
    info = json.loads((root / "meta/info.json").read_text())
    for output_id, source_id in enumerate(ids[:count]):
        episode = dataset.load_episode(names[source_id], "cpu")
        actions = episode.data["actions"].cpu().numpy()
        length = min(len(actions), max_steps) if max_steps is not None else len(actions)
        expected = actions[first:length - last if last else length]
        path = root / info["data_path"].format(episode_index=output_id,
                                              episode_chunk=output_id // info["chunks_size"])
        observations = episode.data.get("obs", {})
        has_proprio = all(key in observations for key in PROPRIOCEPTION_TERMS)
        columns = ["action", "observation.state"] if has_proprio else ["action"]
        table = pq.read_table(path, columns=columns)
        actual = np.asarray(table["action"].to_pylist())
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f"Existing replay episode {output_id} does not match source {source_id}")
        if has_proprio:
            saved_state = np.asarray(table["observation.state"].to_pylist())
            expected_state = np.concatenate([
                observations[key].reshape(len(actions), -1).cpu().numpy()
                for key in PROPRIOCEPTION_TERMS
            ], axis=1)[first:length - last if last else length]
            if not np.array_equal(saved_state, expected_state):
                raise ValueError(f"Existing replay episode {output_id} has different source proprioception")
        if output_id < len(rows):
            row = rows[output_id]
            if (row["episode_index"], row["source_episode_id"], row["source_episode_name"],
                    row["retained_frames"]) != (output_id, source_id, names[source_id], len(expected)):
                raise ValueError(f"Replay source manifest mismatch at episode {output_id}")
        else:
            rows.append(dict(episode_index=output_id, source_episode_id=source_id,
                             source_episode_name=names[source_id], rendered_frames=length,
                             retained_frames=len(expected), recovered_after_save=True))
    if rows and needs_repair:
        temporary = manifest.with_name(f".{manifest.name}.{uuid4().hex}.tmp")
        mode = stat.S_IMODE(manifest.stat().st_mode) if manifest.exists() else None
        stream = open(temporary, "x", encoding="utf-8",
                      opener=lambda name, flags: os.open(name, flags, 0o600 if mode is not None else 0o666))
        target = temporary
        try:
            with stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
                stream.flush()
                if mode is not None:
                    os.fchmod(stream.fileno(), mode)
                os.fsync(stream.fileno())
            temporary.replace(manifest)
            target = manifest.parent
            parent = os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        except OSError as exc:
            if exc.errno is None:
                exc.add_note(f"Cannot repair {manifest} at {target}")
            elif exc.filename is None:
                exc.filename = str(target)
            raise
        finally:
            if target == temporary:
                temporary.unlink(missing_ok=True)
