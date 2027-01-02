[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Isaac Lab 3.0.0](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900)](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)
[![Isaac Sim 6.2](https://img.shields.io/badge/Isaac%20Sim-6.2-76B900?logo=nvidia&logoColor=white)](#1-installation)
[![LeRobot dataset v2.0](https://img.shields.io/badge/LeRobot%20dataset-v2.0-FFD21E?logo=huggingface&logoColor=black)](#2-data--downloads)
[![MIT License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<h1>SimScale<br>
  <sub><sup><a href="https://simscale-agentic.github.io/">[Project Website]</a> <a href="https://arxiv.org/abs/2611.41502">[arXiv]</a> <a href="https://huggingface.co/datasets/simscale-agentic/simscale-datasets">[Data]</a></sup></sub>
</h1>

This repository is a simulation infrastructure for data collection, data generation, large-scale parallel evaluation, and sim-to-real transfer. It uses YAM by default and supports [adding new robots](#73-adding-a-new-embodiment-robot).

**Data Released: 400 hours of synthetically generated data and 1,200 objects** across three bimanual manipulation tasks. See [Data & Downloads](#2-data--downloads).

- 🎮 Record bimanual demonstrations by **teleoperating** the arms with JoyLo or YAM Leader.

  <p align="center"><img src="media/teleop.gif" width="60%" alt="An operator moves the JoyLo leader arms while watching the simulated YAM workstation"></p>

- ♾️ Use **MimicGen** to generate trajectories from a few labeled demonstrations, with different object poses in each episode.

  <p align="center"><img src="media/mimicgen_0.gif" width="32%" alt="Generated bimanual pot pickup and placement, first starting pose"> <img src="media/mimicgen_1.gif" width="32%" alt="Generated pot pickup and placement, second starting pose"> <img src="media/mimicgen_4.gif" width="32%" alt="Generated pot pickup and placement, third starting pose"></p>

- 🎨 Use **domain randomization** to vary material textures and HDRI lighting for sim-to-real transfer.

  <p align="center"><img src="media/domain_randomization_0.gif" width="32%" alt="Pot rollout under warm lighting"> <img src="media/domain_randomization_1.gif" width="32%" alt="Pot rollout with a different pot and worktop finish"> <img src="media/domain_randomization_4.gif" width="32%" alt="Pot rollout with another combination of materials and lighting"></p>

- ⚡ **Evaluate policies in parallel.** The pot task reached **1,679 environment steps/s across 256 environments** on one NVIDIA RTX 5090 before the OVRTX 0.7 upgrade. Each environment used three 320 × 240 RGB cameras. [Benchmark settings and policy evaluation](#45-evaluation-policy-protocol-and-throughput-benchmark)

  <p align="center"><a href="media/parallel_envs.mp4"><img src="media/parallel_envs.webp" width="100%" alt="Animated 64-environment pot task rollout; click to watch the full-resolution video"></a></p>

- 🤖 **Zero-shot sim-to-real deployment.** Each video shows one policy trained for that task in simulation and deployed on the real YAM arms with five different objects. Click a preview to watch all five trials, including the object swaps.

  <p align="center">
    <a href="media/deployment_pot.mp4"><img src="media/deployment_pot.webp" width="32%" alt="YAM arms place a pot on a cooktop"></a>
    <a href="media/deployment_mug.mp4"><img src="media/deployment_mug.webp" width="32%" alt="YAM arms hang a mug on a mug tree"></a>
    <a href="media/deployment_charger.mp4"><img src="media/deployment_charger.webp" width="32%" alt="YAM arms put a charger in a drawer"></a>
  </p>

## Projects Using SimScale

- [SimScale: Agentic Simulation Data Scaling for Sim-to-Real Policy Learning](https://simscale-agentic.github.io/)
- [GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation](https://research.nvidia.com/labs/gear/gr00t-2/)
- [ScheduleGen: Demonstration Generation via Skill Scheduling for Multi-Arm Imitation Learning](https://schedulegen.github.io/)
- [SimFoundry: Modular and Automated Scene Generation for Policy Learning and Evaluation](https://research.nvidia.com/labs/gear/simfoundry/)

## Contents

[1. Installation](#1-installation)<br>
[2. Data & Downloads](#2-data--downloads)<br>
[3. Asset Organization](#3-asset-organization)<br>
[4. Pipeline & Usage](#4-pipeline--usage)<br>
&emsp;[4.1 Teleoperation in Simulation](#41-teleoperation-in-simulation)<br>
&emsp;[4.2 Replay Recorded States to Collect Observations](#42-replay-recorded-states-to-collect-observations)<br>
&emsp;[4.3 Annotate Demos for Data Generation](#43-annotate-demos-for-data-generation)<br>
&emsp;[4.4 Synthetic Data Generation](#44-synthetic-data-generation)<br>
&emsp;[4.5 Evaluation: Policy Protocol and Throughput Benchmark](#45-evaluation-policy-protocol-and-throughput-benchmark)<br>
[5. Tasks](#5-tasks)<br>
&emsp;[5.1 PutPotOnCooktop](#51-putpotoncooktop)<br>
&emsp;[5.2 HangMugOnTree](#52-hangmugontree)<br>
&emsp;[5.3 PutChargerInDrawer](#53-putchargerindrawer)<br>
[6. Robot Dynamics Alignment](#6-robot-dynamics-alignment)<br>
&emsp;[6.1 Tune and Inspect Gravity Compensation](#61-tune-and-inspect-gravity-compensation)<br>
&emsp;[6.2 Align Simulation kp/kd to the Real Arm](#62-align-simulation-kpkd-to-the-real-arm)<br>
[7. How-To Guide](#7-how-to-guide)<br>
&emsp;[7.1 Changing Parameters](#71-changing-parameters)<br>
&emsp;&emsp;[7.1.1 Overview](#711-overview)<br>
&emsp;&emsp;[7.1.2 Common Parameters](#712-common-parameters)<br>
&emsp;&emsp;&emsp;[7.1.2.1 Simulation Rate and Episode Length](#7121-simulation-rate-and-episode-length)<br>
&emsp;&emsp;&emsp;[7.1.2.2 Parallel Envs and Device](#7122-parallel-envs-and-device)<br>
&emsp;&emsp;&emsp;[7.1.2.3 Camera Pose and Intrinsics](#7123-camera-pose-and-intrinsics)<br>
&emsp;&emsp;&emsp;[7.1.2.4 Add a Camera](#7124-add-a-camera)<br>
&emsp;&emsp;&emsp;[7.1.2.5 Rename a Saved Dataset Key](#7125-rename-a-saved-dataset-key)<br>
&emsp;&emsp;&emsp;[7.1.2.6 Which Arm Grasps Which Object](#7126-which-arm-grasps-which-object)<br>
&emsp;&emsp;&emsp;[7.1.2.7 Object Spawn Randomization](#7127-object-spawn-randomization)<br>
&emsp;&emsp;&emsp;[7.1.2.8 Render and Recorded Resolution](#7128-render-and-recorded-resolution)<br>
&emsp;&emsp;&emsp;[7.1.2.9 Recorded-Frame Trimming](#7129-recorded-frame-trimming)<br>
&emsp;&emsp;&emsp;[7.1.2.10 Controller Gains and Grasp Thresholds](#71210-controller-gains-and-grasp-thresholds)<br>
&emsp;&emsp;&emsp;[7.1.2.11 Domain Randomization](#71211-domain-randomization)<br>
&emsp;&emsp;&emsp;[7.1.2.12 Controller Gain Randomization](#71212-controller-gain-randomization)<br>
&emsp;[7.2 Defining a New Task](#72-defining-a-new-task)<br>
&emsp;[7.3 Adding a New Embodiment (Robot)](#73-adding-a-new-embodiment-robot)<br>
&emsp;[7.4 Assisted Grasping](#74-assisted-grasping)<br>
[8. Repository Structure](#8-repository-structure)<br>
&emsp;[8.1 Directory Layout](#81-directory-layout)<br>
&emsp;[8.2 Environment and Robot Architecture](#82-environment-and-robot-architecture)<br>
[9. Acknowledgments](#9-acknowledgments)<br>
[10. Citation](#10-citation)<br>
[11. Contact](#11-contact)

## 1. Installation

Use **uv 0.12.21 or newer** to install the project from the repository root.

```bash
uv sync --locked
```

If setup or the first follower launch on Ubuntu cannot find CMake or a C++ compiler, install the build tools below and retry.

```bash
sudo apt update
sudo apt install -y cmake build-essential
```

## 2. Data & Downloads

> Released trajectories were generated with **Isaac Lab 2**. This code uses **Isaac Lab 3**, so replayed motion may differ.

Use the helper script to download the full dataset, one task, or just the files you need. By default it saves everything under `./simscale_datasets/`. [SimScale datasets on Hugging Face](https://huggingface.co/datasets/simscale-agentic/simscale-datasets)

```bash
uv run scripts/download_data.py --all                                  # whole dataset
uv run scripts/download_data.py --domain_randomization                 # HDRIs and materials
uv run scripts/download_data.py --task PutPotOnCooktop                  # all pot data
uv run scripts/download_data.py --task PutPotOnCooktop --parts lerobot  # generated pot trajectories
uv run scripts/download_data.py --task PutPotOnCooktop --parts objects  # ./simscale_datasets/tasks_data/PutPotOnCooktop/<source>/objects/
uv run scripts/download_data.py --task PutPotOnCooktop --task HangMugOnTree \
    --parts teleop,annotated,objects  # demos, annotations, and objects for both tasks
```

`--parts` accepts any comma-separated combination of `objects`, `teleop`, `annotated`, and `lerobot`. Omit it for all four. Both source collections are included by default. Add `--source human_source` or `--source simscale_source` to choose one.

You can also use the Hugging Face CLI directly. This downloads the generated pot trajectories from both source collections.

```bash
uv run hf download simscale-agentic/simscale-datasets --repo-type dataset --local-dir ./simscale_datasets \
    --include "tasks_data/PutPotOnCooktop/*/lerobot_mimic_domain_randomization/**"
```

```text
simscale-agentic/simscale-datasets/
├── HDRIs/indoor/{train,eval}/
├── materials/{train,eval}/<category>/
└── tasks_data/<task>/<source>/              # human_source or simscale_source
    ├── objects/<category>/<instance>/       # root USD, configuration layers, asset_size.json
    ├── teleop/                              # source demonstrations (HDF5)
    ├── annotated/                           # demonstrations with per-arm subtask labels
    └── lerobot_mimic_domain_randomization/  # generated LeRobot shards (Parquet + video)
```

<div align="center">

<table>
  <thead>
    <tr align="center">
      <th width="22%">Path</th>
      <th width="36%">What it is</th>
      <th width="42%">Used by</th>
    </tr>
  </thead>
  <tbody>
    <tr align="center">
      <td><code>HDRIs/<wbr>indoor/<wbr>{train,eval}/</code></td>
      <td>HDR environment maps for scene lighting</td>
      <td><code>--hdris_path</code> for replay, generation, and throughput benchmarks. Use <code>--hdris-path</code> for policy evaluation.</td>
    </tr>
    <tr align="center">
      <td><code>materials/<wbr>{train,eval}/</code></td>
      <td>MDL materials and their textures</td>
      <td><code>--materials_path</code> for replay, generation, and throughput benchmarks. Use <code>--materials-path</code> for policy evaluation.</td>
    </tr>
    <tr align="center">
      <td><code>objects/</code></td>
      <td>USD object instances and their dimensions, grouped by category</td>
      <td><a href="#task-asset-roles"><code>--asset NAME=PATH</code> by task</a> for an instance, or <code>--assets_root_path</code> for the objects directory</td>
    </tr>
    <tr align="center">
      <td><code>teleop/</code></td>
      <td>Human or SimScale source demonstrations in HDF5</td>
      <td><code>--dataset_file</code> in replay and <code>--input_file</code> in annotation</td>
    </tr>
    <tr align="center">
      <td><code>annotated/</code></td>
      <td>HDF5 demonstrations with subtask labels for each arm</td>
      <td><code>--input_file</code> in DexMimicGen generation</td>
    </tr>
    <tr align="center">
      <td><code>lerobot_<wbr>mimic_<wbr>domain_<wbr>randomization/</code></td>
      <td>Generated LeRobot v2.0 shards with actions, proprioception, and camera videos</td>
      <td>Dataset loaders and external training pipelines that read LeRobot v2.0</td>
    </tr>
  </tbody>
</table>

</div>

**Play a local LeRobot v2.0 recording**

Use SimScale's `LeRobotDataset` to read camera frames with PyAV. The pinned LeRobot reader calls `torchvision.io.VideoReader`, which the simulator's torchvision version lacks. Set `root` to the folder that contains `meta/info.json`.

```python
from simscale.datasets.lerobot import LeRobotDataset

dataset = LeRobotDataset("local/recording", root="path/to/recording", local_files_only=True)
sample = dataset[0]
for camera in dataset.meta.video_keys:
    print(camera, sample[camera].shape)
```

Each camera returns a float32 RGB tensor with shape `(3, height, width)` and values in `[0, 1]`.

**Dataset coverage by task and source**

<div align="center">

| Task ID | Source Demo | # Objects | # Episodes | # Hours |
| :---: | :---: | :---: | :---: | :---: |
| `PutPotOnCooktop-v0` | Human | 80 | 3,900 | 14.55 |
| `PutPotOnCooktop-v0` | SimScale | 320 | 14,200 | 65.68 |
| `HangMugOnTree-v0` | Human | 80 | 4,000 | 33.25 |
| `HangMugOnTree-v0` | SimScale | 320 | 15,508 | 133.69 |
| `PutChargerInDrawer-v0` | Human | 80 | 3,900 | 25.99 |
| `PutChargerInDrawer-v0` | SimScale | 320 | 15,400 | 127.92 |
| **Total** | | **1,200** | **56,908** | **401.07** |

</div>

## 3. Asset Organization

Each object collection has an **assets root** with one folder per category and one subfolder per instance.

```
assets_root_path/
├── category_1/                    ← asset category
│   ├── instance_1/                ← asset instance (.usd, asset_size.json, collision meshes)
│   ├── instance_2/
│   └── …
├── category_2/
│   └── …
└── …
```

For example, `Pot/` is a category, and `Pot/cooking_pot_000000/` is one instance. Its directory contains the USD model and `asset_size.json`.

The evaluation examples use three pot and cooktop pairs in `./objects/Pot_eval/` and `./objects/Cooktop_eval/`, selected with `--asset-category`. To evaluate downloaded objects, point `--assets-root` at the collection’s `./simscale_datasets/tasks_data/<task>/<source>/objects/` directory; the evaluator then uses the task YAML category names.

<a name="task-asset-roles"></a>

For teleoperation, pass one `--asset NAME=PATH` per scene object. `NAME` is the name the task uses for the object (its role). `PATH` selects a particular instance. For example, `--asset pot="$TASK_DIR/objects/Pot/cooking_pot_000000"` tells the simulator which pot to load.

<div align="center">

| Task ID | `--asset` key | Category folder under `objects/` |
| :---: | :---: | :---: |
| `PutPotOnCooktop-v0` | `pot` | `Pot/` |
| `PutPotOnCooktop-v0` | `cooktop` | `Cooktop/` |
| `HangMugOnTree-v0` | `mug` | `Mug/` |
| `HangMugOnTree-v0` | `mug_tree` | `MugTree/` |
| `PutChargerInDrawer-v0` | `charger` | `Charger/` |
| `PutChargerInDrawer-v0` | `cabinet` | `Cabinet/` |

</div>

Recordings store the role and `category/instance` for each object. During replay, annotation, and generation, `--assets_root_path` points to the `objects/` directory containing those recorded paths.

Published instances already include `asset_size.json`. For your own mesh, export the USD in meters, then run one of the commands below to write its dimensions. The simulator uses the dimensions to place the object on the table and keep it inside its starting region. Give the main USD file the same name as its instance directory, for example `bowl_01/bowl_01.usda`, so the script and simulator both select it.

```bash
# one asset instance
uv run scripts/precompute_asset_sizes.py --usd /path/to/category/instance/instance.usd

# or a whole category (one subfolder per instance)
uv run scripts/precompute_asset_sizes.py --dir /path/to/category
```

## 4. Pipeline & Usage

Start with your own teleoperation recording or a published HDF5 demonstration. To collect new camera views of the same motion, use **state replay**. It writes a LeRobot v2.0 dataset with Parquet files and camera videos. To generate new motions, **annotate** a demonstration to mark its subtasks, then pass the annotated HDF5 to **DexMimicGen**. Generation writes successful trajectories to HDF5. Add `--save_lerobot` to export them in LeRobot format as well.

Replay, generation, and evaluation can vary scene appearance using the settings in [Domain randomization](#71211-domain-randomization). Teleoperation and annotation use the source appearance. Pass `--help` to any script for its options.

If you agree to the license terms, set `OMNI_KIT_ACCEPT_EULA=YES` to start Isaac Sim without a license prompt. [NVIDIA license agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)

The examples below use one published pot demonstration. Run this block once from the repository root, then choose a stage to try.

```bash
uv run scripts/download_data.py --task PutPotOnCooktop --source human_source --demo pot_000000.hdf5
export TASK_DIR="$PWD/simscale_datasets/tasks_data/PutPotOnCooktop/human_source"
export DEMO="$TASK_DIR/teleop/pot_000000.hdf5"
OUT="$PWD/recorded_data/PutPotOnCooktop"
```

For teleoperation and the throughput benchmark, pass `--asset NAME=PATH` once for each object. Use `pot` and `cooktop` for the pot task, `mug` and `mug_tree` for the mug task, or `charger` and `cabinet` for the charger task. The policy evaluator takes a collection with `--assets-root` and finds the instances for you. [Asset names and category folders](#task-asset-roles)

Replay, annotation, and generation read the object names and instance paths from the input HDF5 file. Pass `--assets_root_path "$TASK_DIR/objects"` so the script can find those instances locally.

### Check an integrated job offline

Set `UV_PROJECT_ENVIRONMENT` to an absolute path outside the pinned checkout.
Run these checks from its root. Use `record` for a recording request and `start prepare reset` for a new job.

```bash
uv run --locked scripts/pipeline.py record /absolute/path/to/recording.json
uv run --locked scripts/pipeline.py start prepare reset /absolute/path/to/job.json
```

Use the [recording and job JSON fields](docs/designs/pipeline-integration/design.md#data-types) and absolute paths.
The task YAML must name the exported USD file in `scene_path`.
Choose a new output directory for each recording or job.

For jobs only, set `simscale_commit` to the full output of `git rev-parse HEAD`.
Select one GPU, one generator, and `hybrid` or `gpu` mode.
Keep the job directory, output directory, and asset root separate.
Keep job and output paths and the temporary log directory (`TMPDIR`) outside demonstration folders.
The first reset saves `job_path/journal.json`, claims the output directory, and hashes the task, scene, demonstrations, and recorded asset folders.
For later checks, use `start` or `resume` followed by `prepare reset`, `prepare annotate`, `trials 10` (only for N > 10), or `production N`, then the absolute path to the job JSON file.
N is `settings.target`. For example, when N is 20, check production with `uv run --locked scripts/pipeline.py start production 20 /absolute/path/to/job.json`.
Retry with `start` and unchanged inputs. Use `resume` only after the journal marks that request as started.

Before hashing, `start` and `resume` deduct ten seconds from the `time_limit_h` budget or whatever time remains, whichever is less.
On a clean exit, the actual hashing time replaces that charge. A crash during hashing leaves the initial charge in place.
With no time left, the command only verifies saved hashes.

The command exits nonzero with the cause and log path, including when validation passes and execution is unavailable.
It does not reserve a GPU, start Isaac Sim, or mark a request as started.

### 4.1 Teleoperation in Simulation

Use either **JoyLo** or [**YAM Leader**](https://i2rt.com/products/yam-leader) to control the simulated arms. Both connect to the same simulation follower.

In the first terminal, start the follower. This example loads the pot and cooktop. For another task, substitute its object names and paths. [Asset names by task](#task-asset-roles)

```bash
uv run --locked scripts/launch_follower.py --task PutPotOnCooktop-v0 \
    --asset pot="$TASK_DIR/objects/Pot/cooking_pot_000000" \
    --asset cooktop="$TASK_DIR/objects/Cooktop/induction_cooktop_000000" \
    --port 11333 --enable_cameras --demos_per_asset 3 \
    --data_output_dir "$OUT/teleop" --data_output_filename "teleoperation_$(date +%Y%m%d_%H%M%S)"
```

A recording starts at the current robot and object poses and contains one sample per environment step (30 Hz by default). The command above writes all saved episodes to one timestamped HDF5 file under `$OUT/teleop`.

Then, start your chosen leader from the repository root in a second terminal on the computer connected to the hardware.

**JoyLo.** Use the calibration file for your own arms. The example uses the filename from the [JoyLo calibration guide](packages/joylo/README.md#1-calibrate-joylo-hardware).

```bash
uv run --project packages/joylo --locked packages/joylo/scripts/launch_joylo.py \
    --joylo_port /dev/ttyUSB0 \
    --joint_config packages/joylo/configs/joint_config_yam_gello.yaml \
    --port 11333 --enable_recording
```

Position the arms, then press **X** to start recording. Press **X** again to save the episode or **HOME** to discard it and reset the task.

**YAM Leader.** Connect each YAM Leader Arm to a separate CAN interface. The `packages/robot_control` project includes the i2rt hardware driver. Replace `can0` and `can1` with the left and right interfaces. If the follower runs on another computer, replace `localhost` with its hostname.

```bash
uv run --locked --project packages/robot_control scripts/run_yam_hardware.py leader \
    --address localhost:11333 --left-channel can0 --right-channel can1 --execute
```

The YAM leader polls both arms at 50 Hz by default. Use `--hz` to change the polling rate. Release all handle buttons before the first sync.

<div align="center">

| Handle button | Action |
| :---: | :---: |
| Left top | Start following from the current simulated arm joint angles. |
| Right top | Start recording. |
| Right bottom | Save the demonstration and pause following. |
| Left bottom | Discard the current attempt, reset the task, and pause following. |

</div>

<a name="replay-a-recording"></a>

### 4.2 Replay Recorded States to Collect Observations

State replay renders each pose and writes a LeRobot dataset. The example keeps every frame, preserves recorded actions and proprioception, and produces new top and wrist camera videos. Use a fresh output directory for each export.

When the recording includes saved states, state replay and annotation restore the scene before each action. If there is one more state than actions, the last state is the result of the final action. Without saved states, annotation restores the initial scene once and runs the actions. The resulting motion can differ from the recording.

With equal counts, replay compares the recorded arm and finger positions with the saved states. If the joints stay still and match the saved states but differ from the reset pose, replay starts from the first saved state. Without joint observations, replay assumes the recorder saved states after each action.

If the first joint readings differ from the reset pose, replay checks the later readings against the preceding states. When they match and joint motion confirms the timing, the log says `Reconstructed initial joint positions`. Replay uses the first measured arm and leading finger positions for frame zero. Object poses, velocities, and unobserved joints still come from the reset snapshot. The source recording stays unchanged.

If the log says `Replay timing is ambiguous`, compare the named episode's first moving frame with the source before using the export. The observed joints fit both layouts and the first state matches the initial scene. Replay assumes the recorder saved states before each action. If it saved them afterward and the first action changed nothing, motion can appear one frame early.

Batched replay records each saved episode in `meta/replay_sources.jsonl` and syncs the row to disk before saving the next episode. Keep this manifest in a regular file without hard links or symbolic links. The `meta/` directory cannot be a symbolic link.

To resume a stopped export, repeat the original command with `--resume`. This requires `--replay_mode state`, `--state_render_only`, and a batch size greater than one.

If `meta/info.json` reports zero episodes, `meta/episodes.jsonl` must be empty or missing. Use the actual dataset directory because the recorder refuses to move a symbolic link. It moves the dataset to a backup beside the output folder, prints the backup path, and starts fresh without parsing the old manifest.

If the dataset contains saved episodes, replay checks them against the source. It rejects invalid JSON, duplicate keys, mismatched source IDs or frame counts, extra rows, and gaps of more than one row. If all requested episodes are saved and the manifest is complete, replay can finish with a read-only manifest. Appending episodes requires write access to the manifest.

Replay can restore a missing final row or newline. Repair needs write access to `meta/`. When replacing an existing manifest, replay preserves its owner, group, permission bits, and POSIX access control list. If repair stops midway, it can leave a `.replay_sources.jsonl.*.tmp` file. Resume ignores these files.

If replay cannot restore those permissions or sync the temporary file to disk, the original manifest stays in place. If replay cannot sync the `meta/` directory after replacement, the repaired manifest is already in place. Fix the access or storage problem and retry with `--resume`.

With `--state_render_only --camera_renderer isaac_rtx --device cuda:0`, replay uses Isaac Lab’s transform conversion to keep camera views aligned with recorded poses between physics steps. Physics stays on the GPU.

To watch the replay on a machine with a display, omit `--headless`. Keep `--enable_cameras` to record the camera views.

```bash
uv run scripts/replay_data.py --task PutPotOnCooktop-v0 --dataset_file "$DEMO" \
    --assets_root_path "$TASK_DIR/objects" --episode_ids 0 --replay_mode state --state_render_only \
    --discard_first_n_frames 0 --discard_last_n_frames 0 --output_root "$OUT/replay" \
    --task_description "Put the pot on the induction cooktop" \
    --observation_modalities rgb,proprioception --enable_cameras --headless
```

To check whether the recorded actions still complete the task, use action replay. It restores the starting pose, sends each recorded action to the controller, and reports whether the task succeeded. The gripper clamp limits further closing once the fingers grasp an object.

```bash
uv run scripts/replay_data.py --task PutPotOnCooktop-v0 --dataset_file "$DEMO" \
    --assets_root_path "$TASK_DIR/objects" --episode_ids 0 --replay_mode action \
    --diagnostics_only --diagnostics_dir "$OUT/diagnostics" --enable_gripper_clamp --headless
```

#### Freeze a YAM action replay baseline

Use a clean baseline checkout and a case directory outside it. For each [task ID](#task-asset-roles), put the instance folders under `$CASE/assets/<task-id>/<category>/`.
Use the two-drawer cabinet `two_drawer_cabinet_000000` for charger.
Put one successful recording per mode in `$CASE/fixtures/<task-id>/` as `cpu.hdf5` and `cuda:0.hdf5`.
Keep each recording self-contained. External HDF5 links, external storage and virtual datasets can leave inputs outside the recorded hashes.
Make sure `demo_0` is the first episode in HDF5 group order. On each test copy, set the `/data/demo_0` attributes `device` and `success` from the recording log.
Use `cpu` or `cuda:0` for `device` and a true boolean for `success`. Keep the original unchanged.

```bash
uv run --locked scripts/check_openarm.py yam "$CASE" --capture
```

Capture runs pot, mug, then charger with CPU then GPU physics, one environment, seed 0, and grasp protection.
It saves five traces, freezes [R14 tolerances](docs/designs/openarm/prd.md#action-replay), then checks a sixth replay.
Diagnostics include each articulation's joint positions and each object's XYZ and XYZW pose after every action.

Keep every run under `$CASE/output/`. After a pass, copy the printed directory to a new `$CASE/baseline/`.
Run `uv run --locked scripts/check_openarm.py yam "$CASE"` to verify hashes and repeat the comparisons offline without a GPU.
Use the capture CPU and software for exact tolerance checks. Simulator comparisons across revisions also require the same GPU and assets.
An inconclusive result exits nonzero and blocks release. This check covers baseline action replay only.

### 4.3 Annotate Demos for Data Generation

Annotation marks where each arm finishes a subtask, such as grasping or releasing the pot. Use `--auto` to replay the source demonstrations and save those labels in a new HDF5 file.

```bash
uv run scripts/mimic/annotate_demos.py --task PutPotOnCooktop-Mimic-v0 --auto --seed 42 \
    --input_file "$DEMO" --output_file "$OUT/annotated.hdf5" \
    --assets_root_path "$TASK_DIR/objects" --headless
```

For manual annotation, omit `--auto` and `--headless`. In the viewer, **N** plays, **B** pauses, **S** marks the next signal in the printed list, and **Q** skips the episode. A signal shared by both arms appears only on the first pass that needs it.

For the pot task, mark these signals in order on each pass.

| Pass | Signals |
| --- | --- |
| Left arm | `left_grasping`, `pot_ready`, `above_obj1`, `post_release_replay_done` |
| Right arm | `right_motion_started`, `both_grasping` |

Mark `above_obj1` when the pot is over the cooktop. Mark `right_motion_started` when the right arm approaches the pot after the left arm grasps it.

Both passes use the same frame numbers. Mark `both_grasping` **before** the frame you marked for `pot_ready` on the left pass. For example, if `pot_ready` is at frame 254, mark `both_grasping` at frame 253 or earlier. Mark `post_release_replay_done` at least 16 frames after `pot_ready` to allow for the task’s timing offsets.

Keep subtask boundaries off the first and last frames. Manual annotation skips an episode if boundaries are out of order or too close together, or if a timing offset puts a start or target outside the recording. Each arm needs at least one frame per remaining subtask.

By default, generation adds 15 frames to `right_motion_started` for the charger task and to `left_tree_motion_started` for the mug task. In both cases, four subtasks remain on that arm. For a recording with frames 0 through 436, mark the signal by frame 418 so those subtasks can use frames 433 through 436.

To correct a skipped episode, repeat annotation with a fresh output filename. Also repeat annotation if an older manual pot file lacks `above_obj1` or `right_motion_started`.

Use the newly generated annotations for the next step. In `annotated_pot_000000.hdf5` from dataset revision `cf30d459`, the first joint observation is the reset pose. Each subsequent joint observation matches the preceding frame in the source demonstration.

Use the same physics device when comparing subtask boundaries across runs. CPU and GPU physics can detect release at different frames.

<a name="44-synethetic-data-generation"></a>

### 4.4 Synthetic Data Generation

DexMimicGen samples new object poses and adapts segments from the annotated motion until it generates the requested number of successful trajectories. This example saves ten successes to HDF5 and LeRobot, including all three RGB views.

```bash
uv run scripts/mimic/generate_dataset.py --task PutPotOnCooktop-Mimic-v0 --seed 42 \
    --input_file "$OUT/annotated.hdf5" --assets_root_path "$TASK_DIR/objects" \
    --output_root "$OUT/generated" --num_envs 1 --generation_num_trials 10 \
    --enable_gripper_clamp --save_lerobot \
    --task_description "Put the pot on the induction cooktop" \
    --observation_modalities rgb,proprioception --enable_cameras --headless
```

For state-only generation, omit `--save_lerobot`, `--observation_modalities rgb,proprioception`, and `--enable_cameras`. To randomize training images, add `--enable_domain_randomization` with the training paths from [Domain Randomization](#71211-domain-randomization).

To continue a stopped run, add `--resume` to the same command. Keep the output folder, settings, and total number of successful trajectories unchanged. MimicGen writes the HDF5 metadata before the first trial, so a run can resume with zero successful episodes.

MimicGen buffers each trial until it succeeds or fails. Resetting an environment discards only that environment’s buffered state and camera frames. If you stop during a trial, resume starts a new trial. When a streamed recording reopens for writing, the recorder moves a final episode marked `_in_progress` to `_resume_quarantine`.

With `--save_lerobot`, the recorder saves HDF5 state before queuing the matching LeRobot episode. If either save fails or is interrupted, stop the run and correct the cause before restarting with `--resume`. If trimming removed every frame, check `--discard_first_n_frames` and `--discard_last_n_frames`. Use a new output folder if you change those settings.

Matching episode counts alone cannot confirm that older recordings are paired correctly. Before moving extra HDF5 episodes to `_resume_quarantine`, resume compares each LeRobot episode’s actions with the HDF5 actions after frame trimming. It stops if the actions differ or LeRobot has more episodes. Preserve both outputs and check the settings. If you cannot verify the pairing, start a new run in a separate folder. Identical action sequences cannot distinguish two trials.

Resume checks the `total` attribute on the HDF5 group `/data`. If it’s missing, has the wrong type, or disagrees with the retained episodes, resume stores the sum of their sample counts as a single signed 64-bit integer.

To quarantine episodes or repair the sample count, resume edits a temporary copy next to the HDF5 file. Allow enough free space for one more HDF5 file. Resume replaces the original only after it finishes writing the copy. A clean resume skips the copy.

If recovery stops midway, repeat the same `--resume` command. A forced stop can leave a hidden file named `.simscale-resume-<random>.tmp`. Resume ignores these copies. Remove them only after the writer has stopped. If LeRobot metadata is missing or its episode counts disagree, preserve the original output for inspection and start a new run in a separate folder.

LeRobot records H.264 video with YUV 4:2:0 chroma subsampling. The recorded width and height must be positive and even. Set `--image_downsample_factor` to a positive integer. The default camera features use the sensor dimensions divided by this factor, rounded down. At 320 × 240, a factor of 7 gives 45 × 34 and the recorder rejects it before opening the dataset. A factor of 8 gives 40 × 30.

For custom video features, specify the final RGB shape as a list or tuple of Python integers in the order `(height, width, 3)`. Use `["height", "width", "channels"]` for the video axis names. The recorder downsamples the input image and checks it against that shape. For a 92 × 68 input and a factor of 2, declare `(34, 46, 3)`.

For embedded RGB images, use positive dimensions in the same order. For channels first, declare `(3, height, width)` with axis names `["channels", "height", "width"]`. Both layouts accept `channel` as an alias for `channels`. If you omit axis names or leave them empty, the recorder uses height, width, channel order. New datasets store axis names as a list so LeRobot can load the camera layout. The input pixels still use height, width, channel order. Only video dimensions must be even. On resume, keep the same channel order even if both layouts have the same shape.

The `processing` section of `meta/metadata.json` includes `rgb_encoding` only for datasets with video.

LeRobot needs `ffmpeg` with `libx264` and MP4 output, plus `ffprobe`. Set `SIMSCALE_FFMPEG_DIR` to the directory containing both executables to select an installation. The CI probe also checks the `lavfi` input, MOV output, `-fps_mode passthrough`, `-enc_time_base` and the `aac`, `png`, `jpeg2000` and `libx264rgb` encoders.

Overlapping encodes in one process share the same FFmpeg directory. Wait for active encodes to finish before selecting a different directory.

Before publishing an episode, the recorder flushes the Parquet table and its parent directories to disk. Episode saves reject occupied frame, table and video destinations and symlinks in those paths inside the dataset. Table and video folders inside the dataset must not end in `.mp4` or `.parquet` because LeRobot counts matching folders as files during consolidation. Episode saves and consolidation reject hard links to metadata files.

Before calling `LeRobotDataset.add_frame`, the recorder checks each available RGB array against the declared dimensions after downsampling. It checks every frame destination and tests camera folder access at the start of each generation save and each streamed flush. If a file occupies the destination, move it outside the dataset. If the folder check fails, restore write access. If either check fails, Python callers can fix the problem and retry the streamed replay flush or save on the same recorder. A write can still fail after these checks.

When you resume a dataset with at least one saved episode, the open dataset determines which cameras and numeric columns to save. Listing only a subset in `features` does not remove the others. Supply the pixels for each stored camera using the original robot camera mapping.

If `meta/info.json` reports zero episodes, the recorder backs up the interrupted dataset and creates a new one. Use the original settings and supply the full custom schema. Passing `features={}` in this case creates a dataset without cameras or numeric observations.

The recorder skips unused joint, gripper and camera tensors before converting observations to NumPy. A state-only dataset uses the action shape to count environments and ignores the action values. If the dataset includes both action and state, each retained frame must supply both, even if the resume request lists only one. The default bimanual schema stores two flat arrays of 14 values each. For each arm, provide six joint values and one separate gripper value. Alternatively, provide seven values per arm with the gripper last and omit both separate gripper observations. The recorder checks the layout of retained rows before saving them.

Consolidation uses the full dataset schema for modality mappings. Both `meta/modality.json` and `meta/metadata.json` list every video camera by its saved name. For example, `observation.images.front` appears as `front`.

A finite value can overflow the storage type. Integer columns reject fractional values. Boolean columns accept only zero and one. For integer state columns, the recorder preserves exact joint and gripper values even when the input types differ. It converts each valid row to the column type before combining frames. A numeric conversion error identifies the element, source value and storage type. Retrying a streamed replay sends the same invalid frame. A numeric conversion error during generation blocks further saves on that recorder.

For custom numeric columns, check how LeRobot reads the saved values. Parquet preserves `uint64` values of `2**63` or larger, but the pinned LeRobot reader converts integers to signed 64-bit tensors and consolidation can fail. With PyTorch’s default settings, the reader converts `double` values to 32-bit floats. For example, `1e40` is finite in Parquet and becomes infinity in the tensor.

If `add_frame` raises, it may already have buffered values or written some camera images. Do not retry on that recorder. The same applies if an accepted frame’s PNG is missing or damaged. Preserve the failed output and correct the cause.

For generation, follow the `--resume` checks above to keep paired episodes when the settings are unchanged. Use a separate folder if the fix changes the settings or dataset schema, or if you cannot verify the pairing.

The replay CLI exits on these errors. After correcting the cause, follow the [recovery instructions](#recovering-an-interrupted-recording) below.

Generation and streamed replay decode each camera image before publishing episode metadata. Each source must be a regular **8-bit RGB PNG** with the camera height and width in `meta/info.json`. Grayscale, indexed-color, RGBA and 16-bit files fail this check. Retained action and state values must be finite before and after conversion to the dataset’s storage type. LeRobot stores `float` as 32-bit and `double` as 64-bit.

#### Recording paths

Choose a recording folder whose full path contains none of `::`, `$`, `*`, `?` or `[`. Hugging Face Datasets can interpret these as a different location or a pattern that matches other recordings. Avoid `::` in camera keys. Custom Parquet paths must also avoid `::` and `$`. Datasets can expand environment variables in these paths.

Use the actual folder name, including any `%` characters. The recorder escapes them for FFmpeg when it builds the input pattern. Do not double them yourself.

LeRobot reads episode data from `data/<folder>/<file>.parquet`. Every table must appear exactly once in the Hugging Face Datasets `train` split. A name such as `train-training-000000.parquet` can match twice. Use ordinary names such as `data/custom/row_000000.parquet`. Avoid hidden paths, folders starting with `__`, and split names such as `test` or `validation` in folders and filenames. Table paths must sort in episode order, including the next episode when you resume. Use enough leading zeros in custom templates for the largest index you plan to record.

For custom paths, the recorder checks that each new table belongs at the end of the training split before publishing the episode. It reuses the previous table’s split check when only the values of ASCII digits change, as in `row_000009.parquet` to `row_000010.parquet`. It also reuses the check for a hexadecimal suffix such as `row_000009.parquet` to `row_00000a.parquet` in the same folder. The suffix must start the filename or follow a dash, period, underscore or space. This shortcut excludes `data/data/`, where Datasets recognizes sharded filenames. Other changes trigger a fresh scan.

Consolidation checks the order of saved tables only. Resume also checks the next path. Before checking the training split, resume moves any unpublished table at that path to quarantine. It restores the table if the split check fails.

If an append fails the split check or the next path sorts before a saved table, repair the paths before appending again.

1. Stop the recorder and back up the entire dataset, including the PNGs. Work on a copy. Changing `data_path` alone leaves existing tables under their old names.
2. Use the original `data_path` in `meta/info.json` and the episode indices in `meta/episodes.jsonl` to identify the saved tables. Move any unpublished table outside the dataset. It does not count as a saved episode. If you cannot verify which tables belong to saved episodes, stop and restore a known good backup.
3. Choose a template that keeps every table in the training split and sorts in episode order. For example, use `data/repaired/row_{episode_index:06d}.parquet` in a new folder for indices below one million.
4. Move each saved table to its new path using its original episode index. Never overwrite an existing file. Set `data_path` in `meta/info.json` to the new template.
5. Resume with the original recording settings. Verify the saved episode count before appending.

Video paths must end in lowercase `.mp4` and stay outside `data/`, `images/`, `.resume_quarantine/`, and `meta/`.

Use a distinct path inside the dataset for each camera and episode. Camera feature keys must be single filenames without null bytes. LeRobot counts folders ending in `.mp4` or `.parquet` as media, so avoid those suffixes in folder names and camera keys. Camera keys also cannot end in the reserved cleanup suffixes `.pending-cleanup`, `.mp_` or `.parque_`. Media paths cannot contain `..` or pass through symlinks. If a file blocks a parent directory, move that file outside the recording before resuming. Even an empty file blocks a new PNG, table or video write. Metadata write targets cannot be symlinks or hard links.

Resume rejects conflicting paths in `meta/info.json` before loading the dataset. Resume and cleanup both reject camera videos that share a file through hard links. A hard link to a backup outside the dataset is fine.

Streamed replay checks for worker errors before flushing images and again before saving episode metadata. It can flush images while the previous video encodes. When the queue is full, the next streamed save waits for space before it commits the episode. Switching to `save_episode()` waits for outstanding replay encodes. Switching back to streamed replay waits for pending saves before flushing frames.

If the encoder fails, later queued episodes keep their PNGs. The recorder saves each episode before submitting it for encoding. If submission stops before the recorder registers the job, the PNGs stay in place. After registration, the worker can finish and remove the PNGs after verifying the videos, even if you interrupt the save.

If you interrupt a streamed save while waiting for image writes or queue space, retry it before recording more frames. Once any frames have been flushed, you cannot discard that episode, restart recording or switch to `save_episode()` until you finish the streamed save. You can also close the recorder and reopen the dataset to replay the missing episode.

For single-environment replay, an image queue can fill partway through a flush. If slot zero still has frames to write, finish its save before recording in another environment. If all retained frames have already been flushed, you can retry slot zero even when another environment has buffered frames. Those frames remain available for a separate save.

A failed streamed save blocks further saves on that recorder once LeRobot starts consuming the episode buffer. This includes failures before it writes the episode table and interruptions while printing the final status after a successful save. The recorder waits for pending encodes to finish or fail before reporting the save error. If encoding also fails, the traceback shows both errors. Flushing frames, saving, waiting for encoding, consolidating and closing report the failure again.

An earlier encoder error can stop the current save before it commits, even if you see PNGs. Close the recorder and fix the cause. Follow the [recovery steps](#recovering-an-interrupted-recording) if metadata verification failed. In Python, reopen with `resume=True` and check `episode_count` against the expected number of saved episodes. Replay only missing episodes. Call `consolidate()` to rebuild missing videos for saved episodes.

Before encoding, streamed replay checks the video paths for the current episode. Consolidation checks the paths for all saved episodes. These checks create missing output directories, which can remain empty if a later check fails. If a file blocks a camera directory, move it outside the dataset. If the recorder cannot create a video, check write and search (execute) permissions on its parent directory. Keep the source PNGs in place while you fix the problem and retry.

#### Checks before removing source images

Run consolidation as the owner of `meta/info.json` with access to its group. When you call `LeRobotRecorderManager.consolidate()`, the recorder writes updated video information to a temporary file under `meta/.video-info-*/`. It checks and flushes the file before replacing `meta/info.json`. If the write fails or the recorder cannot preserve the owner, group, mode or POSIX access control list, the previous file and source images stay in place. Asynchronous saves submitted during consolidation wait until it finishes before writing frames or publishing metadata. Other metadata writes can still stop partway through. Keep a backup outside the recording.

Consolidation and streamed replay recheck the PNG sequence before encoding a missing video. For cameras stored as images, every Parquet row must contain a decodable 8-bit RGB PNG with the declared dimensions. The Hugging Face image feature must enable decoding and leave the mode unset or use `RGB`. The decoded dimensions must still match after applying EXIF orientation. Resume checks each embedded image before LeRobot loads the table, even if its source file is gone. It compares the bytes with each remaining PNG.

Resume and consolidation check every Parquet table, even after PNG cleanup. They verify episode numbers, frame numbers and global row indices. They reject nulls and nonfinite values. Each episode must list exactly the tasks its rows use, once each. Each task must appear in `meta/tasks.jsonl`.

In Parquet validation errors, `row` counts from zero within the episode. The `index` column counts from zero across the dataset. On resume, LeRobot can reject a damaged table before the recorder reports a row.

Before saving and on readback, the recorder checks each timestamp against `frame_index / fps` seconds. Each timestamp and each gap between consecutive frames must be within 0.1 ms of the expected value. The recorder also checks gaps using LeRobot's arithmetic. LeRobot rounds floating-point timestamps to 32 bits before subtracting them. Integer timestamps must fit both the saved column and LeRobot's signed 64-bit integers. LeRobot subtracts them before rounding the gap.

Video lookup requires a floating-point timestamp column. Each video timestamp must differ from its table timestamp by **less than 0.1 ms**. The difference must also stay below the limit when LeRobot rounds both timestamps and the limit to 32-bit floats in seconds. Resume checks both conditions before rebuilding missing videos.

The recorder encodes each missing video in a temporary directory beside its destination. It decodes the result before publishing it without overwriting an existing file. Before deleting source PNGs, replay and consolidation decode the published video again to catch damage after publication. Use storage that supports hard links or the Linux `renameat2` operation with `RENAME_NOREPLACE`. If encoding fails, keep the PNGs and any previously verified videos. An abrupt stop can leave a `.encoding-*/video.MP4` file beside the destination. Once the recorder has stopped, move leftover staging directories outside the recording before copying or uploading it. Never use a staged file as a finished video.

Save LeRobot JSON metadata as UTF-8 without a byte order mark. Each entry in `meta/stats.json` must include nonempty `mean`, `std`, `min` and `max` values. Statistics must remain finite when PyTorch loads them. The recorder computes statistics for every feature whose dtype contains `float`. If the file exists, it must cover those features. The four values and any `q01` and `q99` quantiles must match the declared numeric feature shape, including for `double`. Optional RGB camera statistics must have shape `(3, 1, 1)`.

With `--resume`, batched replay verifies all saved episodes before it removes any remaining source PNGs in one batch. Leave space for the rebuilt videos alongside those PNGs. Replay cleans up new episodes individually.

On Linux, replay can reuse path checks for consecutive episodes with complete videos. It watches media directories and video files on the same local ext2, ext3, ext4, XFS, or tmpfs device. Replay checks all paths again if a watched path changes, the mount table changes, or watches are unavailable. Keep other writers out of the recording for the whole session. Inotify can miss memory-mapped writes. Consolidation always checks all paths.

Streamed replay verifies the current episode even after cleanup has removed its PNGs. Replay reads the table and videos to compute SHA-256 checksums. An immediate retry can skip decoding if the checksums match and no source frames remain. Before removing PNGs, replay checks the metadata and media paths for all published episodes. Saves can prepare frames during these checks, but they must wait to publish an episode. Each table must exist. Before flushing shared metadata, replay checks and flushes the source PNGs and directories for every missing video. It also flushes other episodes’ existing videos and their parent directories unless it has already flushed those files in this session and their file state still matches. A long queue increases this work. Keep the default of one pending encode to limit repeated reads. Each published table and existing video must be a regular file distinct from the others. A table at the next unpublished episode's path blocks cleanup. These checks can delay the next save as the recording grows.

Replay reads all of `meta/episodes.jsonl` before cleanup. If the bytes it verified earlier still match, it parses only new records. If earlier bytes changed, it checks every record again.

Consolidation checks the entire recording before removing any PNGs. Resume and consolidation decode every video again to catch damage after cleanup. This can take time on long recordings. The recorder flushes the batch's tables and videos, the shared LeRobot metadata, and their directories to disk. It then rechecks their state and the camera folders. Before deleting PNGs, it removes the pending flush marker and syncs its directory. A failed check or flush preserves the source images for that batch. A failure during deletion itself can leave some images removed. Cleanup leaves unrelated files in place. Keep other writers out of the recording until cleanup finishes.

If a verified video exists, cleanup tolerates missing PNGs from an earlier cleanup. A directory, symbolic link or other nonregular entry at an expected frame path stops cleanup before it removes any images in that batch. Move the unexpected entry outside the recording and retry.

Move extra `.mp4` and `.parquet` files or directories out of `images/` and `.resume_quarantine/` before consolidation. LeRobot counts those names across the dataset.

#### Recovering an interrupted recording

Before encoding, the recorder creates an empty `.publishing-<episode_index>` directory in the camera folder under `images/`. It removes the directory after publishing the video. If the marker remains, stop the recorder and back up the recording. Move any unexpected contents of the marker directory outside the dataset. If the video also exists, resume stops. Verify the complete PNG sequence before moving the disputed video outside the dataset. Leave the empty marker in place, then resume and consolidate to rebuild the video.

If the PNGs are incomplete or damaged, replace the disputed video from a matching backup. Verify the camera, episode, frame contents and timing before removing the empty `.publishing-<episode_index>` directory and resuming. If you cannot verify either source, keep the backup and the marker and start a new recording.

If a check fails, stop the recorder and back up the recording, including all remaining PNGs. Restore damaged tables and metadata from a matching backup before reopening the recording. For metadata errors, check `meta/info.json`, `meta/episodes.jsonl`, `meta/tasks.jsonl`, and `meta/stats.json` if present. If a camera folder changed, verify that the folder and frames belong to the episode before restoring them.

A forced stop can leave a `meta/.video-info-*/` directory. After you stop the writer and verify the live `meta/info.json`, remove the leftover directory. If only `meta/stats.json` is damaged, move it outside the recording. Reopen the recorder and call `consolidate(run_compute_stats=True)` to regenerate the statistics.

If resume reports a timestamp mismatch between a video and its Parquet table, it leaves the video in place. Compare both files with a matching backup. Restore the damaged file before retrying.

If a video is missing or resume moved it to `.resume_quarantine/`, check the PNGs for that camera and episode. With a complete set of valid PNGs, run consolidation after resuming to rebuild the video. If any frames are missing or damaged, restore the video or its source frames from a matching backup before resuming.

If a table occupies the next unpublished episode's path, back it up before resuming. Replay checks this path even when all source PNGs are gone.

If `meta/.pending-flush` or `meta/.pending-table-flush` exists, resume stops. Generation with `--resume --save_lerobot` checks both markers before changing the paired HDF5 file or clearing the completion flag.

A save creates `meta/.pending-table-flush` before flushing the new table. It removes the marker after the table and directory flushes succeed. The recorder creates `meta/.pending-flush` before it syncs the publication marker, flushes staged video information or flushes the recording for PNG cleanup. After a power loss, the marker can reappear even if the earlier flush succeeded. A failed flush blocks further saves and cleanup in that session. If storage prevents the recorder from restoring the marker, a new session cannot detect the failure.

If either marker remains or a flush fails, stop the writer and back up the recording. Repair any storage faults and verify affected files against a matching backup. A second flush can succeed even after data loss. If the failed path is unknown, check the entire recording. Restore damaged files. For a suspect video, you can instead verify every source PNG and move the video outside the dataset. Remove any remaining flush markers only after verification and repairs. Reopen the recording and run `consolidate()` to rebuild missing videos.

For saved episodes, `meta/tasks.jsonl` must contain at least one task. Each task name and each index must appear exactly once. Indices must be consecutive integers starting at zero. The task count must match `total_tasks` in `meta/info.json`. Resume checks these requirements before moving files.

For datasets with saved episodes, `total_videos` in `meta/info.json` must equal the episode count times the number of video cameras. This counts videos that still need encoding. If the count is wrong, restore the matching metadata from a backup.

Before moving any files in a dataset with saved episodes, resume compares each Parquet table’s row count with its episode length in `meta/episodes.jsonl`. If the row counts disagree, restore the matching table from a backup. If the final episode entry is complete but lacks a newline, the recorder adds one before appending the next entry. Resume ignores regular `.DS_Store` files under `data/`. Move other unexpected files out of `data/` before retrying.

When you resume a dataset with saved episodes or consolidate a recording, the recorder stops if it finds names ending in `.pending-cleanup`, `.mp_` or `.parque_` under `images/` or `.resume_quarantine/`. Streamed replay checks all camera folders for the current episode before deleting any of them. These names can come from an interrupted cleanup by a recorder that stages extra media. Stop the writer and back up the files. For confirmed staged files, remove the `.pending-cleanup` suffix or change `.mp_` to `.mp4` and `.parque_` to `.parquet`. Keep recovered extras outside the dataset so LeRobot does not count them as episodes. Never overwrite an existing file.

Resume can move unpublished files to `.resume_quarantine/` before it detects a problem with another file. It checks the next episode’s configured table and video paths, including custom paths. The recorder adds `.interrupted` and a number if needed to avoid overwriting earlier copies. It shortens long names from the left to fit the filesystem limit. If a parent folder has a cleanup suffix, the recorder puts the backup directly in `.resume_quarantine/`. Keep the quarantined files until you verify recovery. Resume decodes every frame of each saved video and compares its timestamps with the episode table, even after PNG cleanup.

Fix any file access, disk space or decoder problems before retrying. For state replay with `--state_render_only` and `--batch_size` greater than one, retry the same command with `--resume`. Use a fresh `--output_root` for other replay modes or if you change the input or settings.

For generation, check whether LeRobot saved the episode in `meta/episodes.jsonl`. If `meta/info.json` reports zero episodes and `meta/episodes.jsonl` is missing or empty, resume moves the entire dataset to a backup next to the original folder. It prints the backup path and starts a fresh dataset. If the recording folder itself is a symbolic link, resume stops before moving it. Retry with the path to the actual folder.

- **No episode entry.** If `meta/info.json` has the same episode count as `meta/episodes.jsonl`, fix the recording problem and restart with `--resume` to generate a replacement trial. PNGs alone cannot restore the trial. If the counts disagree, preserve the output and start a new run in another folder.
- **Saved episode.** Retry with `--resume`. The recorder reuses valid videos. It checks every PNG needed to rebuild missing, damaged, or incompatible videos before moving any affected MP4 to `.resume_quarantine/`.

If two expected videos share one file, verify that both original PNG sequences are complete, move the aliased MP4 paths outside the dataset, then retry `--resume` to rebuild them. Keep the moved videos until you verify playback.

A replacement MP4 must have major brand `isom`, `mp41` or `mp42`, one H.264 video stream in `yuv420p` format and no audio. Every frame must decode. The resolution, frame rate, frame count and timestamps must match the recording. New video recordings use the same frame rate for the table and the video. If FFmpeg rounds a requested rate, the recorder prints the rate it uses. For example, `30.00001` becomes `30`, while `30000 / 1001` and `29.97` remain distinct rates.

Use a finite, positive frame rate even for recordings without video. When resuming in Python, pass the original requested rate or the rate saved in `meta/info.json`. Resume keeps the saved rate. If a rebuilt video would drift out of sync, resume leaves the damaged video in place. Re-encoding at the same rate cannot correct the drift.

LeRobot uses 32-bit timestamps by default. On resume, the recorder checks new timestamps in the saved column type before appending. Long episodes can exceed the timing limits. If rounding causes a failure, keep the original files and record shorter episodes in a new folder.

When you restore a video, check that it belongs to the same camera, episode and run. The recorder cannot distinguish different footage with matching dimensions, format and timing. It may reuse a misplaced MP4 and delete the original PNGs. Keep a backup until you verify playback.

If the recorder reports `No decoder available` or `Cannot read camera video`, check file access and confirm that PyAV can decode the original codec. A damaged codec tag can cause the same error. If the path ends in `.encoding-*/video.MP4`, the recorder discards the temporary file and keeps the PNGs. Fix the decoder or file access problem before retrying.

The recorder leaves published videos in place. If the error persists and you have all the original PNGs, move the affected MP4 outside the dataset. Keep that copy until you verify the rebuilt video. Retry generation with `--resume`. For replay, `--resume` works only with batched state-render-only replay.

If a rebuild fails, inspect the camera's episode folder under `images/`. The numbered PNGs must start at zero and match the episode's `length` without gaps. A two-frame episode needs exactly `frame_000000.png` and `frame_000001.png`. Move extra frames outside the dataset. Restore missing or damaged originals from a backup and retry. If cleanup already removed the PNGs, restore the original compatible video or the complete PNG sequence. If neither is available, start a new run in a different output folder.

### 4.5 Evaluation: Policy Protocol and Throughput Benchmark

Give the evaluator a Python function that loads your policy. The evaluator supplies observations from parallel environments, receives actions, and records the results.

#### Check the evaluation preview

Run this from the repository root with `UV_PROJECT_ENVIRONMENT` set to an absolute path outside the checkout.
The [pipeline runner](docs/designs/pipeline-integration/design.md#verification) currently supports only `standalone`.
It checks each pot and cooktop path for the three bundled pairs on both `--devices cpu` and `--devices 0`.
It does not start Isaac Sim or run the policy.

```bash
cases=$(mktemp)
uv run --locked python - > "$cases" <<'PY'
import json
from pathlib import Path

job = {"asset_root": str(Path("objects").resolve())}
print(json.dumps([{"name": "pot", "recording": {"seed": 0}, "job": job}]))
PY
uv run --locked scripts/check_pipeline.py standalone "$cases"
```

Use absolute paths for the JSON file and asset root. Supply at least one case.
Use unique, nonblank names with printable characters. Seeds must be integers from 0 through 2147483647.
The runner exits with 2 for invalid input and 1 for a failed preview.

#### Run the Three Included Pot Pairs

The scripted pot policy runs on three included asset pairs: `000000`, `000003`, and `000004`. It requires RGB observations and the exact instruction `put the pot on the cooktop`. This command opens the simulator viewport and records 50 episodes per pair across 50 parallel environments.

```bash
# The scripted policy has no checkpoint; learned policies put it in --policy-config JSON.
OMNI_KIT_ACCEPT_EULA=YES uv run scripts/eval/evaluate.py \
  --task PutPotOnCooktop-v0 \
  --assets-root ./objects \
  --asset-category pot=Pot_eval --asset-category cooktop=Cooktop_eval \
  --policy simscale.evaluation.programs.scripted_policy:create_policy \
  --output-root results/PutPotOnCooktop_reproduced \
  --episodes 50 --num-envs 50 --timeout-steps 540 \
  --observations rgb,proprioception \
  --task-description "put the pot on the cooktop" \
  --record-video --devices 0
```

The evaluator matches indices in `objects/Pot_eval/` and `objects/Cooktop_eval/`. Results go to `evaluation_summary.json` at the output root and `eval_metadata.json` under each pair's folder. [Example summary](results/PutPotOnCooktop/evaluation_summary.json)

Example outputs from the scripted pot policy:

| Pair | Recorded run | Three videos | Result Summary |
| :---: | :---: | :---: | :---: |
| `000000` | 49/50 | [Success 1](results/PutPotOnCooktop/000000/videos/env_00000_episode_00001_success_20261201_reward100.mp4), [Success 2](results/PutPotOnCooktop/000000/videos/env_00001_episode_00001_success_20261201_reward100.mp4), [Failure](results/PutPotOnCooktop/000000/videos/env_00016_episode_00001_failure_20261201_reward000.mp4) | [Metrics](results/PutPotOnCooktop/000000/eval_metadata.json) |
| `000003` | 49/50 | [Success 1](results/PutPotOnCooktop/000003/videos/env_00000_episode_00001_success_20261201_reward100.mp4), [Success 2](results/PutPotOnCooktop/000003/videos/env_00001_episode_00001_success_20261201_reward100.mp4), [Failure](results/PutPotOnCooktop/000003/videos/env_00016_episode_00001_failure_20261201_reward000.mp4) | [Metrics](results/PutPotOnCooktop/000003/eval_metadata.json) |
| `000004` | 48/50 | [Success 1](results/PutPotOnCooktop/000004/videos/env_00000_episode_00001_success_20261201_reward100.mp4), [Success 2](results/PutPotOnCooktop/000004/videos/env_00001_episode_00001_success_20261201_reward100.mp4), [Failure](results/PutPotOnCooktop/000004/videos/env_00016_episode_00001_failure_20261201_reward000.mp4) | [Metrics](results/PutPotOnCooktop/000004/eval_metadata.json) |

**Object Selection.** Keep both `--asset-category` flags for the bundled `Pot_eval` and `Cooktop_eval` folders. For downloaded assets, use their `objects/` directory and the task YAML categories, `Pot` and `Cooktop`.

Each instance directory must contain `asset_size.json` and a regular `.usd`, `.usda`, or `.usdc` file directly inside it. Extensions are case-insensitive. Nested files count toward the run signature but cannot serve as the root USD file.

By default, every category must have the same numeric instance suffixes. The scripted pot policy requires matching indices. For policies that support every combination, use `--pairing cartesian`. Add `--dry-run` to list the selected pairs without starting Isaac Sim.

**Multiple GPUs.** Use `--devices 0,1` to split asset pairs across two GPUs. Each GPU runs one pair at a time with `--num-envs` parallel environments. List each device once and use one format per run.

- Use decimal indices, GPU UUIDs, or MIG UUIDs. You can abbreviate a UUID to an unambiguous prefix. Keep the original hyphens.
- For legacy MIG IDs, use `MIG-GPU-<full UUID>/<GPU instance>/<compute instance>` with unpadded decimal instance numbers.

The launcher rejects malformed IDs, mixed formats, repeated indices such as `0,00`, and overlapping UUID prefixes even with `--dry-run`. A dry run checks syntax without querying the hardware.

#### Plug In Your Model

Keep your model in an importable package, for example `my_project/my_policy.py`, and install it in the evaluation environment. Follow the [scripted policy's](simscale/evaluation/programs/scripted_policy.py) `predict(inputs)` and optional `on_episode_end(slot)` methods. It reads simulator state and uses its own factory; the shared YAM factory below loads your model class. The wrapper manages history, action chunks, and resets.

| Method | When needed | Your implementation |
| :--- | :--- | :--- |
| `__init__(config)` | Required | Load the checkpoint and set the model to evaluation mode. |
| `predict(inputs)` | Required | Preprocess the selected camera and joint batches, then return absolute YAM joint targets. |
| `on_episode_end(slot)` | Stateful models | Clear that environment's model memory after reset. |

The following class is a template. Replace the `...` expressions with your model's loader and action conversion.

```python
class MyModel:
    def __init__(self, config):
        checkpoint = config["checkpoint"]
        self.model = ...  # Construct the model, load checkpoint, and set evaluation mode.

    def predict(self, inputs):
        # inputs.images: camera name -> uint8 [batch, H, W, 3]
        # inputs.state: measured YAM joints/fingers [batch, 14]
        # inputs.image_history: camera name -> [batch, history, H, W, 3]
        # inputs.state_history: [batch, history, 14]
        # inputs.task_description: one optional instruction string for this batch
        # inputs.slots: original environment indices for this inference batch
        model_inputs = ...  # Prepare the images, joints, and language your model uses.
        prediction = self.model.predict(model_inputs)
        return ...  # Convert prediction to [batch, horizon, 14] absolute YAM targets.
```

Save this JSON at `/path/to/eval.json`. Replace both example paths with your own checkpoint and configuration paths, and match the history and action length to your model.

```json
{
  "model": "my_project.my_policy:MyModel",
  "checkpoint": "/path/to/checkpoint",
  "n_action_steps": 30,
  "image_history_offsets": [-2, -1, 0],
  "state_history_offsets": [0]
}
```

Run the evaluator with your policy configuration:

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run scripts/eval/evaluate.py \
  --task PutPotOnCooktop-v0 \
  --assets-root ./objects \
  --asset-category pot=Pot_eval --asset-category cooktop=Cooktop_eval \
  --policy simscale.evaluation.yam_policy_wrapper:create_policy \
  --policy-config /path/to/eval.json \
  --observations rgb,proprioception \
  --task-description "put the pot on the cooktop" \
  --output-root results/PutPotOnCooktop_my_policy \
  --episodes 10 --num-envs 10 --devices 0
```

**Observations and actions.** By default, `inputs.images` contains `top_camera_rgb`, `left_wrist_camera_rgb`, and `right_wrist_camera_rgb` as uint8 tensors of shape `[batch, 240, 320, 3]`. `inputs.state` and each action contain 14 values in this order: left arm joints, left gripper, right arm joints, right gripper. Each arm has six joint angles in radians and one gripper position in meters. The gripper is −0.0475 when open and 0 when closed on the standard YAM. Convert relative or normalized model outputs to these absolute targets before returning them. [YAM action layout](simscale/robot/yam/action.py)

**Prediction timing.** Return `[batch, horizon, 14]` with at least `n_action_steps` actions, or `[batch, 14]` when `n_action_steps` is 1. You can also return the four named components: `left_arm`, `left_gripper`, `right_arm`, and `right_gripper`. History offsets count control steps backward; missing history repeats the first observation. Set `warmup_steps` to hold the current pose before the first action. If your model keeps memory, clear it in `on_episode_end(slot)` when that environment resets. `inputs.slots` identifies the environment rows in each inference batch.

**Language.** `--task-description` reaches the YAM wrapper as `inputs.task_description` and custom policies as `observations["task_description"]`. For a value that starts with a hyphen, attach it to the option with `=`, as in `--task-description=-x`. Quote text with spaces, as in `--task-description="move -x = 5"`. A different description requires a new output directory when resuming.

**Training settings.** Use `--camera-width`, `--camera-height`, and `--image-downsample-factor` to match your training images. Set history offsets and `n_action_steps` in the policy config to match training. If training used different controller gains or randomization, match them in the [task settings](#71-changing-parameters) or pass a JSON object with the same keys via `--task-overrides`.

**Rollout arguments.** Use positive integers for `--episodes`, `--num-envs`, camera dimensions, `--image-downsample-factor`, and `--timeout-steps`. Set `--seed` to an integer from 0 through 4294967295. For `--observations`, separate names with commas and omit trailing commas. Supported names are `rgb`, `depth`, `proprioception`, and `background_mask`.

A preview (`--dry-run`) checks explicit arguments and lists pairs without reading task overrides. On a real run, the launcher applies camera settings from the command line over the task configuration. Use positive JSON integers for `render_width`, `render_height`, and `image_downsample_factor` in the `rendering` block. For RGB observations, the factor must divide both camera dimensions evenly.

**Video recording.** With `--record-video`, include `rgb` in `--observations` and choose an RGB key from the configured robot with `--video-camera`. The standard YAM keys are `top_camera_rgb` (default), `left_wrist_camera_rgb`, and `right_wrist_camera_rgb`. Both dimensions must be even after downsampling. For example, 320 × 240 with a factor of 8 records 40 × 30 video. A factor of 16 gives 20 × 15, which works for RGB observations alone. The launcher rejects that size for video before writing a run signature.

**Episode results.** The evaluator divides episodes as evenly as possible across environments and reads `info["success"]` and `info["q_score"]` at episode end or timeout. At 30 Hz, `--timeout-steps 540` allows 18 simulated seconds.

For a custom policy wrapper, pass `--policy module:factory`. The evaluator calls `factory(env=env, assets=assets, config=config)` once per asset pair. Return a callable or an object with `act(observations)` that reads `observations["policy"]` and produces a float32 tensor of shape `[num_envs, 14]` on the environment device. [Evaluation worker](simscale/evaluation/worker.py)

For a custom evaluation loop, create the environment in `evaluation` mode. After `env.step(actions)`, read `info["success"]` where `terminated | truncated` is true and clear policy history for those environments. [Environment factory](simscale/utils/task_creation.py), [Evaluation protocol](simscale/evaluation/protocol.py)

#### Resume an evaluation

After the run stops, repeat the command with `--resume` and the same output root. Use one launcher per output root. Keep the pair directories on the same filesystem as the root.

- Keep the policy, seed, task settings, rollout settings, and physics mode unchanged. You can change GPU IDs or the number of GPUs.
- Keep the `--asset-category` flags in the same order. The policy receives roles in that order, or in task order if you omit the flags.
- Preserve key order in policy settings, task overrides, and resolved task and robot settings. JSON whitespace and filesystem listing order do not affect the run signature.
- Choose a new `--output-root` for runs from before signature version 25 or after changing tracked inputs. The signature covers original asset paths, file contents and directory names, including empty directories.

The evaluator checks every selected pair before it starts rollouts or changes saved files. It skips matching completed pairs and distributes the remaining pairs evenly across devices. With `--resume --dry-run`, the preview lists all pairs and leaves device assignments pending. Missing or empty pair directories start fresh. Interrupted pairs restart at episode one and keep earlier recordings in a separate directory.

Before each queued worker starts, the evaluator rechecks the pair directory. It moves each new `.eval_run_signature` into place atomically. Retries keep the original signature. Import probes and workers each get a private copy of the parsed policy settings and task overrides. The policy factory can remove keys from its dictionaries without changing the checkpoint and asset paths in the result.

**Result checks.** The evaluator checks both new and saved results against the requested assets, model, episode count, and timeout. It checks the metrics and checksum before publishing or reusing a result. The success rate must correspond to a whole number of successful episodes, even without recordings. Each published `eval_metadata.json` includes the run signature and a `result_sha256` checksum covering the result and signature. Resume compares the signature with both the requested run and `.eval_run_signature`.

With `--record-video`, each expected episode needs one finalized MP4 with a decodable first frame. The number of recordings labeled `success` must agree with the success rate. These checks cannot detect damage confined to later frames or swapped labels that preserve the count. Restore damaged recordings or choose a new output root.

Use a positive integer for `n_action_steps`. A custom policy can set this attribute to a Python integer or a signed or unsigned NumPy integer. Booleans and durations are invalid. The configured count applies to every pair. If you omit it, the first completed result sets the count. The evaluator rejects inconsistent results before publication or reuse.

The summary uses the results validated during this run. If a result changes after validation, the next resume checks the changed file. The launcher replaces the summary atomically and preserves the previous file’s permission bits. If a write fails, the previous summary remains available. Resume to rebuild it.

**Asset copies.** The launcher copies each distinct asset instance once per launch, including on resume. It hashes the copies and passes those same files to the simulator and policy. Keep the originals stable while it copies them. Allow space in `TMPDIR` for all selected instances. The launcher removes the copies on normal exit.

Keep dependencies inside each instance and use relative references. Absolute references can still read original files. Treat the temporary paths in `assets` as read-only. Workers may share an instance. The category and instance names stay the same. Base policy decisions on relative paths and contents. Temporary paths, listing order and file metadata can vary. Results record the original paths.

Choose an output folder outside the asset instances and checkpoints. Avoid the asset root and category directories. With `--assets-root dataset` and assets in `dataset/objects/`, separate launchers can use `dataset/run-A` and `dataset/run-B`. Inside asset and checkpoint directories the launcher follows links to regular files and rejects links to subdirectories.

**Input checks.** Keep the original inputs in place until the run stops. Use regular files for JSON settings, run signatures, metadata, worker logs, and the summary. The launcher rejects named pipes at these paths.

- For local `checkpoint` and `model_path` values, use a regular file or a directory containing only directories and regular files. Keep outputs outside these directories. The signature includes file contents and directory names, even for empty directories. Timestamps alone do not affect a later resume.
- Local input monitoring requires Linux. The launcher uses inotify to detect moves and deletions of parent directories of tracked inputs, even if they return. It needs read access to those directories up to the filesystem root. Changes on another host through a network filesystem can go undetected.
- Keep `simscale/configs/`, its subdirectories, and their YAML files in place. The launcher checks for changes even to other tasks during a run. On resume, it compares the resolved task and robot settings.
- The launcher tracks adjacent `data/` directories and their `*.npz` files for matching policy and model modules and package initializers. This includes all bundled pot trajectories. These files must be regular files. For other policy data, use `checkpoint` or `model_path`, or choose a new output root when the data changes.

The launcher must be able to list each tracked directory. It hashes each tracked policy, model, and checkpoint file once per run. Before and after each worker, it checks module paths, file lists, and metadata. Adding unrelated entries to tracked directories can stop a run. If a check fails, that queue stops without publishing the affected result. Other workers may finish.

**Python imports.** Both `python scripts/eval/evaluate.py` and `python -m scripts.eval.evaluate` start the worker as a script. Each worker starts with an empty bytecode cache and disables automatic bytecode writes.

Before rollouts, including on resume, the launcher starts a Python process for each pair on each requested device. It checks the worker’s search path and uses `find_spec` to locate the policy module and, for the bundled YAM wrapper, the model module. Parent package initializers may run before Isaac Sim starts. All combinations must resolve to the same tracked inputs. The signature includes the selected module locations. The worker looks up the factory or class during rollout.

The signature tracks matching policy and model files and package initializers in search order, including packages split with `pkgutil.extend_path`. Changing a matching file can invalidate a run even when another file takes precedence. For ZIP imports, the launcher records matching members and hashes the entire archive.

Keep the import path, ZIP archives, policy code and model files unchanged during the run. Metadata checks can miss edits through existing writable memory maps. Python can cache their contents. Use immutable versions for remote models. Choose a new output root if you change untracked dependencies or customize Python startup. The evaluator cannot verify custom import hooks, interpreter flags that affect imports, `.pkg` files, or package locations added outside the search path.

#### Throughput Benchmark

Run the throughput benchmark with the downloaded pot and cooktop:

```bash
uv run scripts/eval/benchmark_eval_throughput.py --task PutPotOnCooktop-v0 \
    --asset pot="$TASK_DIR/objects/Pot/cooking_pot_000000" \
    --asset cooktop="$TASK_DIR/objects/Cooktop/induction_cooktop_000000" \
    --num_envs 256 --num_steps 200 --warmup_steps 30 --seed 0 --device cuda:0 \
    --camera_width 320 --camera_height 240 --image_downsample_factor 1 \
    --camera_renderer ovrtx --render_profile quality --enable_cameras --headless
```

Before the OVRTX 0.7 upgrade, the `quality` profile reached **1,679 environment steps/s** on one RTX 5090 with 256 environments and three 320 × 240 RGB cameras each. The benchmark times physics, rendering, observation assembly, and GPU synchronization in `env.step()`. Appearance randomization and recording were off.

### Check capability evidence

Fetch `origin/main`. At the proposed commit, run `uv run --locked scripts/check_capabilities.py cases.json`.
The checker compares recorded results. It never executes commands from JSON.
Include both input files, the printed versions and Git pins, and supporting logs in the PR. Remove private data first.

1. Review the scenario list against the [evidence requirements](docs/designs/capability-file/prd.md#evidence-for-combinations). The checker cannot detect omissions from this list.
2. In `scope.json`, map each scenario ID to its `kind`, `mode`, `format`, and `combination` as `[stage, task, robot, compute_mode]`. Append the controller for teleoperation.
   Set `changed` to true for a changed entry and false otherwise. In `paths`, list exact repository-relative filenames, including shared code and settings.
   The checker selects marked scenarios and those with changed files. Any change to an Isaac Sim or Isaac Lab package in `uv.lock` selects all scenarios.
3. In the adjacent `cases.json` array, copy each selected scenario without `changed`, `paths`, or `baselines`. Use `[]` if none apply.
   Add `id` with the suffix `@head`, the full commit SHA under test in `revision`, and a `result` object.
   For each run, record `command`, `inputs`, `seed` (null if unavailable), and `exit` in `result`.
   For successful runs, use integer seeds from 0 through 4294967295 for evaluation or 2147483647 for other stages.
   Include `client` and `client_command` for teleoperation. Use null for a running follower’s exit. For a focused test that exits, record its exit code.
   For [permitted reuse](docs/designs/capability-file/prd.md#evidence-for-combinations), fetch the original commit. Give its full SHA in `result.reused_from` and document the comparison in `result.justification`.

| Kind | Additional evidence |
| --- | --- |
| `support` | Record completed `episodes`, `output`, and `schema`. In the schema, list file paths in `layout`, map field names in `fields` to `[type, shape, unit]`, and list action names in `action_order`. List nonnegative integer dimensions per step. Omit the variable episode length. Use `action_order: []` if no actions apply. For `hdf5`, give a file path in `output`. Teleoperation requires `hdf5`. |
| `compatibility` | Include support evidence, lists of `names` and `options`, and a `defaults` map. Use a placeholder in `command` and give each run’s output directory in `output_dir`. For completed episodes, give the artifact path in `output`, relative to `output_dir` or absolute. Use `.` for a dataset at the directory root. Keep each artifact inside its run directory. |
| `exclusion`, `restriction` | Give a `reason` and either a code `citation` or a failed run with `failure`. Repeat exclusions at `@base` unless a name is new (`new: true`). If a run exits zero despite a failure, also describe the failed assertion in `result.failed_check`. For restrictions, name the affected input and any applicable property or condition ID in the scenario’s `affected` string. |
| `condition` | Specify `condition` and `expected` metadata. Record actual `observations` in the result. |
| `property` | Specify `property`, `setting` (`fixed`, `variable`, or `disabled`), Boolean `reset`, a sampling time label in `timing`, and exactly one of `range` or `choices`. Follow the [sampling schedule](docs/designs/capability-file/prd.md#evidence-for-properties). |

For each new rejection, explain in `result.reason` why the baseline run did not qualify or identify the R8 rule it violates.
Repeat compatibility runs at the merge base (`@base`) and [W1 baseline](https://github.com/romoya-robotics/romoya-simscale/pull/47) (`@first`). If only one applies, set `baselines` to `["base"]` or `["first"]`.
Use separate output directories for head and baseline runs across all scenarios. Do not nest run directories. The checker tests the recorded paths and their local symlink targets. Verify the actual locations on the machine that ran the command. Two baselines may share a directory only for the same scenario and original revision. Document any reuse.
For successful evaluation previews (`dry-run` and `resume-complete`), replace episodes and schema with pair IDs in `pairs` and a `workers` count of zero. If present, `episodes` must also be zero.
List the same saved pair IDs in `inputs.saved` in any order for a completed resume.

Key property observations by `target/event`. Use exactly one slash. Give each target a distinct name. Each event has zero or one draw and zero or one update.
For example, pair `"scene/30": {"draws": 1, "updates": 1}` in `expected` with `"scene/30": {"draws": [380], "updates": [380], "value": 380}` in `result.observations`.
Convert samples and readbacks to the same units and precision first. For gain scales, divide measured stiffness by nominal stiffness.
For independent starts, include each command, seed, and outcome in the log. Use distinct events such as `scene/run1:50` and `scene/run2:50`.
Use a separate event for each reset, sampling step, or independent startup. Verify each target that uses the parameter on at least two such occasions. Only the final value in effect counts toward variation. Log fixed updates even without a draw. For disabled sampling, verify zero draws and updates twice per target. Give each unused draw its own event with no update. Explain it in that event’s `unused` field in `expected`.
When one draw feeds several targets or writes, record it with the first update.
Further writes from one draw count as the same observation. For each additional application, create a separate event. Set `draws` to zero and `shared_from` to that first event’s key in `expected`. Record the actual updates for each target.
For no update, expect zero updates and record an empty update list. Give the initial or restored `value` in `expected`.
When a previous update remains in effect, reference it instead with `"same_as": "scene/30"`, for example.
Review these references against the schedule. The checker treats event names as labels and cannot infer their order.

## 5. Tasks

Each task measures success in stages. For example, the pot task checks whether the robot lifted the pot before it checks the placement on the cooktop. MimicGen uses signals such as grasp and release to mark subtask boundaries in a demonstration.

- `simscale/configs/tasks/<task>.yaml` defines the objects, their starting-pose randomization regions, the grasp target for each arm (`grasp_detect`), stage thresholds (`success`), and annotation settings (`mimic_signals`).
- In `simscale/envs/tasks/`, `<task>_manager_cfg.py` sets the nominal object poses, rewards, and episode endings. `<task>_manager.py` checks which stages the robot has completed.
- In `simscale/envs/mimic/`, `<task>_mimic_env_cfg.py` defines the subtasks for each arm. `<task>_mimic_env.py` supplies the object poses and signals used during annotation and generation.

`self.robot.is_grasping()` checks whether both fingers press against the target object with enough force. The mug task also checks where contact occurs on each finger pad. The pot and charger tasks disable this location check. Set the thresholds under `grasp` in `simscale/configs/robot/yam.yaml`. [Choose the grasp target for each arm](#7126-which-arm-grasps-which-object)

### 5.1 PutPotOnCooktop

The robot must meet each condition for several consecutive control steps.

1. **Pick up the pot** with both grippers and lift it more than 5 cm above its resting height.
2. **Place the pot on the cooktop** and release both grippers. The check uses the pot’s distance from the cooktop center in the XY plane, its resting height, and its tilt from upright.

<p align="center"><a href="media/task_pot.mp4"><img src="media/task_pot.webp" width="88%" alt="Episode showing both arms lifting a pot onto the cooktop"></a></p>

### 5.2 HangMugOnTree

The robot completes three stages in order. Each condition must hold for several consecutive steps.

1. **Pick up the mug** with the left gripper and lift it more than 5 cm above its resting height.
2. **Pass the mug to the right gripper.** The right gripper grasps it while it is still elevated, then the left gripper releases it.
3. **Hang the mug on the tree** and release both grippers. The mug’s center must be within the task’s XY tolerance of the tree, and its height must stay stable above its original resting height.

<p align="center"><a href="media/task_mug.mp4"><img src="media/task_mug.webp" width="88%" alt="Episode showing the arms passing a mug and hanging it on the mug tree"></a></p>

### 5.3 PutChargerInDrawer

The left arm handles the charger and the right arm can grasp the drawer handle.

1. **Pick up the charger** with the left gripper.
2. **Open a drawer** beyond the configured threshold.
3. **Release the charger** with the left gripper. Its height must stabilize above its initial height and below the cabinet top.
4. **Close the drawers** to complete the episode.

<p align="center"><a href="media/task_charger.mp4"><img src="media/task_charger.webp" width="88%" alt="Episode showing the arms placing a charger in a drawer and closing it"></a></p>

## 6. Robot Dynamics Alignment

The [robot control package](packages/robot_control/) provides a YAM MJCF model, gravity compensation settings, and scripts to record arm motion. It uses the public i2rt repo.

Align the real arm in two steps: **first tune gravity compensation, then fit
simulation kp/kd to real sinusoidal motions**. SimScale disables gravity on the
simulated arm bodies, so the real arm should compensate its own weight before
comparing controller responses.

The package loads a [YAM MJCF model](packages/robot_control/simscale_control/models/yam_linear_4310.xml) with corrected arm masses and the gravity compensation factors used for the real robot.

### 6.1 Tune and Inspect Gravity Compensation

Tune the gravity factors until the arm can remain at the pose after you release it.
The script sets **arm kp=kd=0**, so the arm torque comes from gravity compensation.
Our default factors are **`[1.0, 1.15, 1.2, 1.325, 1.0, 1.0]`** in
[yam.json](packages/robot_control/simscale_control/yam.json).

From the repository root on the robot machine, replace `can0` with the arm's CAN interface and run:

```bash
uv sync --project packages/robot_control --locked
uv run --project packages/robot_control scripts/run_yam_hardware.py gravity-comp \
    --config packages/robot_control/simscale_control/yam.json --channel can0 --execute
```

Move the arm by hand to different poses and release it gently. It should stay
at the same pose without sagging or rising. To adjust, support the arm and
press **Ctrl-C**, edit `gravity_compensation` in `yam.json` (joint1 through
joint6), then run the command again. Use the same file for motion recording below.
The simulated arm has gravity disabled, so tune compensation on the real arm before comparing its motion with simulation.

### 6.2 Align Simulation kp/kd to the Real Arm

**Execute predefined sinusoidal motions on the real arm and record the trajectory.**
The script first moves the arm to `[0°, 60°, 60°, 0°, 0°, 0°]` over four seconds,
then records a 12-second sinusoidal sweep from 0.3 to 2 Hz with ±0.15 rad amplitude.
Run the commands on the robot machine, one arm at a time.

**Left arm:**

```bash
# Replace can0 with the left arm's CAN interface.
uv run --project packages/robot_control scripts/run_yam_hardware.py record-sinusoid \
    --config packages/robot_control/simscale_control/yam.json \
    --channel can0 --side left \
    --output recordings/real_left.npz --execute
```

**Right arm:**

```bash
# Replace can1 with the right arm's CAN interface.
uv run --project packages/robot_control scripts/run_yam_hardware.py record-sinusoid \
    --config packages/robot_control/simscale_control/yam.json \
    --channel can1 --side right \
    --output recordings/real_right.npz --execute
```

This command executes sinusoidal motion on the real robot. Make sure to clear the
path and avoid colliding with any objects or human. After the countdown, opening
the CAN connection enables the motors. Press Enter to move to the raised pose,
then press Enter again to start recording after checking that the arm has enough
room to move.

<p align="center"><a href="media/sinusoid_motion.mp4"><img src="media/sinusoid_motion.gif" width="320" alt="YAM arm raising followed by sinusoidal motion in simulation"></a></p>

Support the arm as the recording finishes, since the motors will turn off.
The script saves the target and measured joint positions, along with timestamps,
to `recordings/real_left.npz` or `recordings/real_right.npz`. You will use these
files to fit the simulation gains below. The `.summary.json` file saved alongside
each recording shows whether it completed and how closely each joint followed
the target motion.

**Fit the simulation gains.** Copy both `.npz` recordings to the simulator machine. From the repository root with Isaac Lab installed, run:

```bash
# Fit the left arm.
uv run python scripts/fit_sim_gains_isaaclab.py \
    --task yam --arm_side left --device cpu --physics_hz 120 --control_hz 120 \
    --real_npzs recordings/real_left.npz --lm_iters 25 \
    --output_dir fits/left_arm

# Fit the right arm.
uv run python scripts/fit_sim_gains_isaaclab.py \
    --task yam --arm_side right --device cpu --physics_hz 120 --control_hz 120 \
    --real_npzs recordings/real_right.npz --lm_iters 25 \
    --output_dir fits/right_arm
```

The fitter estimates simulation kp/kd from the recorded motion; it does not optimize joint friction. Set `--physics_hz` to the task's simulation integration rate. `--control_hz` sets how often simulated and measured motion are compared; recorded timestamps determine when target commands change. The reports under `fits/left_arm/` and `fits/right_arm/` include the gains and per-joint errors.

**Use the fitted controller in simulation.** Copy the fitted kp/kd from
`real_left_report.json` and `real_right_report.json` into the
controller YAML, using `stiffness` for kp and `damping` for kd, in order from
`joint1` through `joint6`:

- **Robot defaults:** [yam.yaml](simscale/configs/robot/yam.yaml) currently defines
  one `controller` block shared by both arms. Update it to apply the same gains
  to both arms, or add `controller` blocks under `arms.left` and `arms.right`
  to use each arm's fitted gains.
- **Task-specific gains:** set `robot.arms.left.controller` and
  `robot.arms.right.controller` in the task YAML. The
  [mug task](simscale/configs/tasks/hang_mug_on_tree.yaml) provides a complete
  example with different gains for the left and right arms.

Task-specific overrides take precedence over robot defaults. Subsequent simulation
runs load the gains from these YAML files.

The fitter also exports `real_left_task_profile.json` and `real_right_task_profile.json`. Pass either file as `--task_profile` to replay, annotation, or generation to try that arm’s gains. The recording timestamps come from the host loop. Motor command application and sensor acquisition times remain unmeasured.

## 7. How-To Guide

<details open>
<summary><strong>7.1 Changing Parameters</strong></summary>

<a id="71-changing-parameters"></a>

<dl><dd>

<details>
<summary><strong>7.1.1 Overview</strong></summary>

<a id="711-overview"></a>

The simulator reads three configuration files for each task and mode.

- `simscale/configs/defaults.yaml` sets the device, environment count, simulation rate, camera resolution, and domain randomization defaults for each mode.
- `simscale/configs/tasks/<task>.yaml` sets the task’s object randomization, success thresholds, friction, MimicGen signals, runtime arguments, teleoperation pose schedule, and grasp targets.
- `simscale/configs/robot/yam.yaml` holds the camera intrinsics and poses, arm poses, finger geometry, controller gains, and grasp thresholds. A task can override these values in its `robot` block.

To change just one task, edit its task YAML. For example, put a change under `modes.mimicgen` if it should apply only during generation. The loader reads shared defaults first, then the task, then any variant for the exact environment ID. Within each of those, settings for the selected mode take priority. Nested settings merge by key. A new list replaces the entire old list. [Configuration loader](simscale/configs/loader.py)

For a single run, pass `config_overrides` to `create_task_environment`. These values take priority over the YAML files. Replay, annotation, and generation also accept a JSON file with a `config_overrides` block via `--task_profile`. If you start generation with a profile, `--resume` reuses it.

If an edit has no effect, look for the same key in the mode, variant, or overrides used for that run. If the loader rejects a setting, check its spelling and type against the schema. Define new global settings in the schema first. [Configuration schema](simscale/configs/schema.py)

</details>

<details open>
<summary><strong>7.1.2 Common Parameters</strong></summary>

<a id="712-common-parameters"></a>

<dl><dd>

<details>
<summary><strong>7.1.2.1 Simulation Rate and Episode Length</strong></summary>

<a id="7121-simulation-rate-and-episode-length"></a>

Set the physics time step, control decimation, and episode duration in `simscale/configs/defaults.yaml` or in the task YAML.

```yaml
sim:
  dt: 0.00833333333333  # 120 physics steps per second
  decimation: 4         # one control step every four physics steps (30 Hz)
  render_interval: 4    # physics steps between renders
  episode_length_s: 180.0
```

Teleoperation, replay, and DexMimicGen manage their own episode endings. The policy evaluator sets its horizon with `--timeout-steps`, measured in control steps.

</details>

<details>
<summary><strong>7.1.2.2 Parallel Envs and Device</strong></summary>

<a id="7122-parallel-envs-and-device"></a>

The shared defaults use one CPU environment for teleoperation and replay, four CPU environments for DexMimicGen, and 64 CUDA environments for evaluation. The charger task overrides evaluation physics to use the CPU in its task YAML. [Mode defaults](simscale/configs/defaults.yaml)

For generation and the throughput benchmark, use `--num_envs` and `--device` to override the YAML settings. The policy evaluator (`scripts/eval/evaluate.py`) starts 50 environments per worker on GPU 0 by default, including for the charger task. Use `--devices cpu` for CPU physics or `--num-envs` to change the batch size. To change the shared evaluation settings in YAML, edit the mode block below.

```yaml
modes:
  evaluation: {sim: {device: cuda, num_envs: 64}}
```

</details>

<details>
<summary><strong>7.1.2.3 Camera Pose and Intrinsics</strong></summary>

<a id="7123-camera-pose-and-intrinsics"></a>

Set each camera’s pose and intrinsics under `cameras` in `simscale/configs/robot/yam.yaml`.

```yaml
cameras:
  intrinsic_resolution: [640, 480]   # pixel grid used for calibration
  top:
    position: [0.08601, 0.015, 1.72]                  # offset from the prim's parent (m)
    quaternion_opengl: [0.683, 0.183, -0.183, -0.683] # wxyz, OpenGL convention
    intrinsics: {fx: 392.2, fy: 391.7, cx: 318.4, cy: 237.9}
```

The robot YAML stores camera quaternions in WXYZ order. The robot accessor converts them to Isaac Lab’s XYZW order. Set intrinsics at the calibration resolution. The Omniverse pinhole camera scales them for rendering, centers the principal point, and averages the two focal lengths when they differ.

</details>

<details>
<summary><strong>7.1.2.4 Add a Camera</strong></summary>

<a id="7124-add-a-camera"></a>

Add an entry under `cameras` in `simscale/configs/robot/yam.yaml` to include a new view in the scene and observations. For example, this calibrated bottom camera points toward the table. The dataset writer saves its frames under `observation.images.<lerobot_key>`.

```yaml
cameras:
  bottom:
    prim_path: "{ENV_REGEX_NS}/BottomCamera"
    position: [0.2523800996656658, -0.001590174407071329, 0.8431239921905023]
    quaternion_opengl: [-0.5212626883208373, -0.48293434178537387, 0.4749993581553821, 0.5190715182331203]  # WXYZ
    intrinsics: {fx: 392.195617675781, fy: 391.722351074219, cx: 318.389434814453, cy: 237.876312255859}
    lerobot_key: bottom_rgb
```

</details>

<details>
<summary><strong>7.1.2.5 Rename a Saved Dataset Key</strong></summary>

<a id="7125-rename-a-saved-dataset-key"></a>

Set the camera’s `lerobot_key` in `simscale/configs/robot/yam.yaml`. For example, the following change saves top camera frames under `observation.images.head_rgb`.

```yaml
cameras:
  top:
    lerobot_key: head_rgb   # frames now saved as observation.images.head_rgb
```

</details>

<details>
<summary><strong>7.1.2.6 Which Arm Grasps Which Object</strong></summary>

<a id="7126-which-arm-grasps-which-object"></a>

If a task needs to know whether an arm is holding an object, list the arm and object under `grasp_detect` in its task YAML. This example gives both arms finger contact sensors for the pot. The contact thresholds come from `grasp` in the robot YAML.

```yaml
grasp_detect:
  left_arm: [pot]
  right_arm: [pot]
```

A new task that only checks object poses can omit `grasp_detect`. If you subclass a task that defines `CONTACT_OBJECT_NAMES`, set that list to `[]` on your subclass. The factory uses it for both arms when the YAML supplies no targets.

</details>

<details>
<summary><strong>7.1.2.7 Object Spawn Randomization</strong></summary>

<a id="7127-object-spawn-randomization"></a>

Set the range of starting positions and orientations for each object under `objects` in the task YAML.

```yaml
objects:
  pot:
    randomization:
      region_size: [0.40, 0.30]     # full XY region (m), accounting for the object footprint
      orientation_range_deg: 45.0   # ± yaw
```

</details>

<details>
<summary><strong>7.1.2.8 Render and Recorded Resolution</strong></summary>

<a id="7128-render-and-recorded-resolution"></a>

The OVRTX default renders and records at 320 × 240. To change the size for replay, generation, or the throughput benchmark, pass `--camera_width`, `--camera_height`, and `--image_downsample_factor`. The policy evaluator spells these flags `--camera-width`, `--camera-height`, and `--image-downsample-factor`. A factor of 2 halves both image dimensions. To change the shared defaults, edit `rendering` in `simscale/configs/defaults.yaml`.

```yaml
rendering: {render_width: 320, render_height: 240, image_downsample_factor: 1}
```

`--render_profile` accepts `original`, `balanced` (default), and `quality` for OVRTX, Newton Warp, and Newton OptiX. Each backend implements its own lighting and sampling settings. For higher-quality OVRTX images, use `--enable_cameras --render_profile quality`.

OVRTX 0.7 uses one pinhole calibration per tiled render product. With `--ovrtx_product_layout auto` (the default) or `combined`, only views with matching lens and output settings share a product. Different calibrations use separate products, even across environments of the same sensor. Use `--ovrtx_product_layout separate` to keep each sensor's views apart from other sensors. More products can increase GPU memory use and reduce throughput.

In Python, pass `camera_renderer` and `render_profile` to `create_task_environment()`. Omitted values inherit the session settings. For a custom Isaac Lab scene, use `CameraSettings(render_profile="quality").make_renderer_cfg()` from `simscale.rendering` as the sensor's `renderer_cfg`.

<details>
<summary>Camera Backends and Optional Newton Runtime</summary>

Replay, generation, and the throughput benchmark accept `--camera_renderer` and `--render_profile`. The policy evaluator uses the default OVRTX balanced profile for RGB observations. All camera backends use PhysX for task physics. Camera observations require a GPU even with CPU physics.

<div align="center">

| Renderer | Appearance and runtime |
| :---: | :---: |
| `ovrtx` (default) | `original` keeps the renderer’s default bounce limit and ray splitting settings. `balanced` and `quality` trace up to three bounces. `balanced` disables ray splitting and uses matte workstation trim. `quality` enables ray splitting and keeps the authored trim. |
| `isaac_rtx` | Isaac Sim’s Kit RTX cameras in the standard environment. |
| `newton_warp` | Newton’s software ray tracer with diffuse materials in the optional camera environment. |
| `newton_optix` | Newton shading with OptiX acceleration. Use the optional camera environment, a CUDA device (e.g. `--device cuda:0`), and an NVIDIA R590 or newer driver. |

</div>

Install the optional Newton camera runtime in a separate uv environment.

```bash
UV_PROJECT_ENVIRONMENT=.venv-newton-cameras uv sync --locked --no-group newton-base --extra newton-cameras
```

To use that environment, replace `uv run` in the camera examples with `UV_PROJECT_ENVIRONMENT=.venv-newton-cameras uv run --no-sync`. Newton cameras support rigid scenes and pinhole cameras. For RGB training data that uses MDL materials, reflections, and HDRI textures, use OVRTX. Newton’s `balanced` and `quality` profiles use approximate lighting.

To render at 640 × 480 and downsample to 320 × 240, pass `--camera_width 640 --camera_height 480 --image_downsample_factor 2`. On the throughput benchmark, add `--capture_camera_grid views.png` to inspect the rendered views. [Throughput measurements](#45-evaluation-policy-protocol-and-throughput-benchmark)

</details>

</details>

<details>
<summary><strong>7.1.2.9 Recorded-Frame Trimming</strong></summary>

<a id="7129-recorded-frame-trimming"></a>

Replay and generation trim the first four frames and the last frame of each LeRobot episode by default. Both counts must be nonnegative integers. To keep the entire episode, pass `--discard_first_n_frames 0 --discard_last_n_frames 0`. Trimming affects the LeRobot export only. The generated state HDF5 keeps the full trajectory.

</details>

<details>
<summary><strong>7.1.2.10 Controller Gains and Grasp Thresholds</strong></summary>

<a id="71210-controller-gains-and-grasp-thresholds"></a>

Set shared proportional (kp) and derivative (kd) gains in `simscale/configs/robot/yam.yaml` under `controller`. Each arm has entries `joint1` through `joint6` and `yam_gripper`. Edit a joint’s existing entry to change its nominal gains.

```yaml
controller:
  joint2: {stiffness: 55.0, damping: 3.5}
```

To change the pot task only, put the following in `simscale/configs/tasks/put_pot_on_cooktop.yaml`. Both arms inherit the shared task value, then the left arm overrides just its stiffness. The resulting joint 2 gains are kp 60 and kd 3.5 on the left, kp 55 and kd 3.5 on the right.

```yaml
robot:
  controller:
    joint2: {stiffness: 55.0, damping: 3.5}
  arms:
    left:
      controller:
        joint2: {stiffness: 60.0}
```

Grasp detection uses `grasp.normal_force_thresh` and `grasp.check_pad` in the same robot YAML. A task can override these under `robot.grasp`. The `grasp_detect` map selects which object each arm monitors. [Robot configuration](simscale/configs/robot/yam.yaml)

</details>

<details>
<summary><strong>7.1.2.11 Domain Randomization</strong></summary>

<a id="71211-domain-randomization"></a>

Set the lighting and material ranges under `domain_randomization` in `simscale/configs/defaults.yaml`, or override them in a task YAML.

To render the textures assigned to each published object, use the default appearance.
For different textures or lighting, enable `--enable_domain_randomization` during
replay, generation, or the throughput benchmark. Choose the assets for the effect you want.

- **Replace materials** with MDLs from `--materials_path`.
- **Vary lighting** with environment maps from `--hdris_path`.
- **Vary shader properties** on the existing materials during replay or generation
  with `--enable_material_properties --disable_material_replacement`. This works
  without downloading a material library or HDRIs.

Pass `materials/train/` to `--materials_path` for data generation or `materials/eval/` for evaluation on held-out materials. Each split groups MDL files by category, with the textures beside each `.mdl` file. To download the materials, run `uv run scripts/download_data.py --materials`.

The policy evaluator uses `--enable-domain-randomization`, `--materials-path`, and `--hdris-path`. For pot evaluation with held-out MDL materials, use CPU physics (`--devices cpu` for evaluation or `--device cpu` for the throughput benchmark). OVRTX still renders on the GPU.

```
materials/
├── train/   (Wood/Ash.mdl + Ash/ textures, Metals/, Plastics/, Carpet/, …)  ← --materials_path for generation
└── eval/    (held-out materials, same categories)                           ← --materials_path for evaluation
```

For lighting, pass `HDRIs/indoor/train/` to `--hdris_path` during generation or `HDRIs/indoor/eval/` during evaluation.

```
HDRIs/indoor/
├── train/   (abandoned_bakery-4k.hdr, …)   ← --hdris_path for generation
└── eval/    (billiard_hall-4k.hdr, …)      ← --hdris_path for evaluation
```

To use your own assets, point the corresponding flag at your lighting or material
directory. Place `.hdr` files in the lighting directory and group `.mdl` files
with their textures by material category. You can pass a split directory directly.

</details>

<details>
<summary><strong>7.1.2.12 Controller Gain Randomization</strong></summary>

<a id="71212-controller-gain-randomization"></a>

At reset, the simulator can sample a new stiffness (`kp`) and damping (`kd`) for joints 1 through 6 of each arm in each environment. It samples uniformly between the scale factors you set, relative to that joint’s [nominal gains](#71210-controller-gains-and-grasp-thresholds). The grippers keep their configured gains.

To enable this for DexMimicGen, edit the task YAML. The example varies `kp` by ±10% and `kd` by ±15%. A joint with nominal gains of 60 and 4 will draw `kp` between 54 and 66 and `kd` between 3.4 and 4.6.

```yaml
modes:
  mimicgen:
    robot:
      controller_randomization:
        enabled: true
        kp_scale: [0.90, 1.10]
        kd_scale: [0.85, 1.15]
```

- To use a **fixed controller**, set `enabled: false`. Every reset uses the nominal gains.
- To **vary only one gain**, keep `enabled: true`. Set `kd_scale: [1.0, 1.0]` to vary only stiffness, or `kp_scale: [1.0, 1.0]` to vary only damping.
- To **change the range**, edit either pair of scale factors. For example, `kp_scale: [0.95, 1.05]` samples within 5% of nominal stiffness. Use positive bounds in ascending order, or equal bounds for a fixed multiplier.

Place the block under `modes.evaluation`, `modes.teleoperation`, or `modes.replay` to enable randomization in that mode. The YAM default is off; the mug task enables the ranges above for DexMimicGen. [YAM defaults](simscale/configs/robot/yam.yaml), [Mug task settings](simscale/configs/tasks/hang_mug_on_tree.yaml)

<details>
<summary>Inspect the Effective Gains Before Launching the Simulator</summary>

```python
from simscale.configs import get_task_config
from simscale.robot.spec import get_robot

cfg = get_task_config("HangMugOnTree-Mimic-v0", "mimicgen")
robot = get_robot("yam", overrides=cfg.get("robot", {}))
for side in ("left", "right"):
    print(side, robot.controller_gains(side)["joint2"])
print("Reset gain ranges", robot.controller_randomization)
```

`controller_gains` returns the nominal gains for the selected arm. `controller_randomization` returns the reset scale ranges, or `None` when disabled.

</details>

</details>

</dd></dl>

</details>

</dd></dl>

</details>

<details>
<summary><strong>7.2 Defining a New Task</strong></summary>

<a id="72-defining-a-new-task"></a>

Suppose you want the robot to push a block into a goal region. You need to tell the simulator where the block starts and how to recognize success. The existing YAM environment supplies the arms, cameras, and actions.

**1. Name the objects.** Create `simscale/configs/tasks/place_block.yaml` and give the task a Gymnasium ID, such as `PlaceBlock-v0`. Under `objects`, give the block a name. This name is its *role*. It stays the same when you swap in a different asset.

For example, `self.scene["block"]` looks up the object named `block`, and `--asset block=/path/to/block_000000` chooses which block to load. The YAML’s `category: Block` tells the policy evaluator where to find other blocks under `--assets-root`. Each instance directory contains a USD file and `asset_size.json`. [Asset layout](#3-asset-organization)

**2. Build the scene and its reset events.** In `simscale/envs/tasks/place_block_manager_cfg.py`, add the block to a `YamBimanualSceneCfg` and choose where it can start. The example uses a rigid body. For an object with moving parts, see how the charger task adds an articulated drawer. [Charger scene](simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py)

<details>
<summary>Example: Add a Block and Its Reset Event</summary>

In `place_block.yaml`, the block starts within a 30 × 20 cm region. Its initial yaw can vary by up to 15 degrees in either direction.

```yaml
env_names: [PlaceBlock-v0]
objects:
  block:
    category: Block
    randomization:
      region_size: [0.30, 0.20]
      orientation_range_deg: 15
```

In `place_block_manager_cfg.py`, use `block` when you add the object, reset its pose, and check whether it has fallen. The scene gives the starting XY position. At reset, the simulator samples an offset within the configured bounds.

```python
from isaaclab.utils import configclass

from simscale.envs.task_terms import (
    SparseSuccessRewardsCfg, TaskTerminationsCfg, below_table, object_pose_reset,
)
from simscale.envs.tasks.yam_bimanual_env_cfg import BaseEventsCfg, YamBimanualEnvCfg
from simscale.envs.yam_bimanual_scene import YamBimanualSceneCfg
from simscale.objects.rigid import rigid_task_object
from simscale.robot.yam import ROBOT


@configclass
class PlaceBlockSceneCfg(YamBimanualSceneCfg):
    block = rigid_task_object(
        "block", mass=0.1, pos=(0.65, 0.10, 0.85), rot=(0.0, 0.0, 0.0, 1.0)
    )


@configclass
class PlaceBlockEventsCfg(BaseEventsCfg):
    reset_block_position = object_pose_reset("PlaceBlock-v0", "block")


@configclass
class PlaceBlockTerminationsCfg(TaskTerminationsCfg):
    block_below_table = below_table("block", ROBOT.table_position[2])


@configclass
class PlaceBlockEnvCfg(YamBimanualEnvCfg):
    scene: PlaceBlockSceneCfg = PlaceBlockSceneCfg(num_envs=1, env_spacing=3.0)
    events: PlaceBlockEventsCfg = PlaceBlockEventsCfg()
    terminations: PlaceBlockTerminationsCfg = PlaceBlockTerminationsCfg()
    rewards: SparseSuccessRewardsCfg = SparseSuccessRewardsCfg()
    obj_name_to_event_name: dict[str, str] = {"block": "reset_block_position"}
```

</details>

**3. Decide what counts as success.** In `place_block_manager.py`, subclass `YamBimanualEnv`. Suppose the goal is a circle on the table. This method checks whether the block is within 3 cm of the goal center in each environment.

```python
def get_task_success(self):
    xy = self.scene["block"].data.root_pos_w.torch[:, :2] - self.scene.env_origins[:, :2]
    goal_xy = xy.new_tensor([0.85, 0.10])
    return (xy - goal_xy).norm(dim=-1) < 0.03
```

The base class also asks for `get_current_task_info()`, which reports progress during teleoperation, and `_reset_task_progress(env_ids)`, which clears any stages you track. For the block, the reset method can be empty because success depends only on its current position.

For policy evaluation, return the finished episode’s result in `info["success"]` from `step()`, even when Isaac Lab resets that environment in the same step. The pot manager shows how it keeps track of a successful pick and place. [Pot manager](simscale/envs/tasks/put_pot_on_cooktop_manager.py), [Shared success checks](simscale/utils/task_logic.py)

**Grasp detection.** The block example scores success from its position, so it needs no finger contact sensors. To detect a left-hand grasp, add `grasp_detect: {left_arm: [block]}` to the task YAML. [Grasp Detection](#7126-which-arm-grasps-which-object), [Assisted Grasping](#74-assisted-grasping)

**4. Register the task and try an episode.** Add this at the end of `place_block_manager.py`, after defining `PlaceBlockManager`.

```python
import gymnasium as gym

from simscale.envs.tasks.yam_bimanual_env import make_task_env
from .place_block_manager_cfg import PlaceBlockEnvCfg


def make_place_block_env(**kwargs):
    kwargs.setdefault("env_name", "PlaceBlock-v0")
    return make_task_env(PlaceBlockEnvCfg, PlaceBlockManager, **kwargs)


gym.register(id="PlaceBlock-v0", entry_point=make_place_block_env)
```

Import the module in `simscale/envs/tasks/__init__.py` so the entry scripts recognize `--task PlaceBlock-v0`. Try one episode with the block outside the goal and another with it inside. Only the second should succeed.

**Optional: generate demonstrations with DexMimicGen.** Add `PlaceBlock-Mimic-v0` to `env_names` if you want to generate trajectories from source demonstrations. The pot task has two files you can use as a template.

- In the [Mimic configuration](simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py), the task configuration also inherits from `MimicEnvCfg`. Its `subtask_configs` list for each arm defines which object the motion follows and which signal ends each subtask.
- In the [Mimic environment](simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py), `get_object_poses(env_ids)` supplies a 4 × 4 world pose per selected environment for each reference object. `get_subtask_term_signals()` supplies the per-environment flags used to annotate the source demonstration. Register the Mimic ID with `make_mimic_env` and import the module in `simscale/envs/mimic/__init__.py`.

Replay one successful demonstration, annotate it, and generate a trajectory before collecting a larger dataset. [Replay](#42-replay-recorded-states-to-collect-observations), [Annotation](#43-annotate-demos-for-data-generation), [Generation](#44-synthetic-data-generation)

</details>

<details>
<summary><strong>7.3 Adding a New Embodiment (Robot)</strong></summary>

<a id="73-adding-a-new-embodiment-robot"></a>

Start with the calibration you have for the new robot. Keep measured values in YAML. Use Python to load its USD model, map actions to joints, and expose observations to a policy. [YAM example](simscale/robot/yam)

1. **Describe the robot** in `simscale/configs/robot/<name>.yaml`. Specify arm base poses, open and closed gripper positions, camera poses and intrinsics, finger geometry, PD gains, and grasp thresholds. Call `get_robot("<name>")` to load the file as a `RobotSpec`. [YAM configuration](simscale/configs/robot/yam.yaml), [RobotSpec](simscale/robot/spec.py)

2. **Bind the robot to Isaac Lab** in `simscale/robot/<name>/`. Use `ArticulationCfg` to load its USD model and configure joint drives and gains. Define which joint each action column controls. [YAM package](simscale/robot/yam), [YAM action layout](simscale/robot/yam/action.py)

   For two arms with parallel-jaw grippers, subclass `BimanualRobot` and pass it your robot’s specification. For a different hand, implement its grasp checks in an `EndEffector` subclass. Set `END_EFFECTOR_CLS` on your arm class to use that hand, then set `ARM_CLS` on your robot class to use that arm. [BimanualRobot](simscale/robot/bimanual_robot.py), [YamRobot](simscale/robot/yam/yam.py)

3. **Build and register an environment for the new robot.** Define a scene with its arms and cameras. For joint position control, declare a `JointPositionActionCfg` for each arm and gripper in action order. Expose their positions as observations. The YAM factory builds a YAM scene, and its environment constructs a `YamRobot`. Give your robot a factory that loads its own specification and constructs its robot class, then register its tasks with Gymnasium. If the joint layout changes, adapt any YAM-specific teleoperation or policy code you plan to use. [YAM base environment and factory](simscale/envs/tasks/yam_bimanual_env.py), [YAM policy interface](simscale/evaluation/yam_policy_wrapper.py)

To recalibrate the existing YAM, edit its camera poses, gains, table geometry, or finger geometry in the [YAM configuration](simscale/configs/robot/yam.yaml).

</details>

<details>
<summary><strong>7.4 Assisted Grasping</strong></summary>

<a id="74-assisted-grasping"></a>

Thin surfaces can slip between the fingers even after the gripper closes because they make little contact with the fingertips. Grasp assistance helps the gripper hold an object until the task calls for release.

Choose a `mechanism` under `grasp_assist` in the task YAML. Use `friction` to increase fingertip friction, `target_friction` to increase friction on selected object surfaces, or `fixed_joint` to attach the object to the gripper while held. Set it to `none` to disable the assist.

For example, the mug task increases friction on the left fingertips after detecting a continuous grasp for 0.3 seconds. [Mug configuration](simscale/configs/tasks/hang_mug_on_tree.yaml)

```yaml
grasp_assist:
  left:
    mechanism: friction
    arm: left_arm
    target: {object: mug}
    grasp_delay_s: 0.3
    friction: {high: 100.0}
```

For a new task, call `build_grasp_assists(self, cfg.grasp_assist)` in the task manager. Update each assist with the task’s grasp and release conditions each control step, and reset it when the corresponding environment resets. [Grasp assist implementation](simscale/utils/grasp.py), [Mug task manager](simscale/envs/tasks/hang_mug_on_tree_manager.py)

</details>

## 8. Repository Structure

### 8.1 Directory Layout

```text
simscale-dev/
├── media/                             figures, previews, and videos for both READMEs
├── objects/                           bundled USD assets for three matching evaluation pairs
│   ├── Pot_eval/                      pots 000000, 000003, and 000004
│   └── Cooktop_eval/                  cooktops with the same IDs
├── results/
│   ├── PutPotOnCooktop_reference.json  reference result, 50 episodes per pair
│   └── PutPotOnCooktop/               evaluation summary, per-pair JSON, and three videos per pair
├── simscale/                          core simulation package (YAM environment, robot model, configs)
│   ├── robot/                         shared robot classes and YAM bindings
│   │   ├── spec.py                    RobotSpec: IsaacLab-free view of a robot (links, joints, calibration)
│   │   ├── robot.py                   generic Robot, Arm, EndEffector, Gripper, Finger (grasp detection)
│   │   ├── bimanual_robot.py          BimanualRobot pairs the left and right arms
│   │   └── yam/                       YAM-specific binding
│   │       ├── yam.py                 YamRobot and build_yam_articulation (per-arm USD and drives)
│   │       ├── action.py              YamActionLayout: arm and gripper indices in the 14-value action vector
│   │       ├── arm/                   YAM arm USD and textures
│   │       ├── workstation/           workstation USD and meshes
│   │       └── calibration/           arm and camera calibration files
│   ├── envs/
│   │   ├── launcher.py               start the simulation runtime and configure cameras
│   │   ├── manipulation_env_cfg.py    ManipulationEnvCfg holds settings shared across robots
│   │   ├── manipulation_env.py        ManipulationEnv handles randomization, recording, and pose schedules
│   │   ├── yam_bimanual_scene.py      YamBimanualSceneCfg defines the arms, cameras, and workstation
│   │   ├── tasks/
│   │   │   ├── yam_bimanual_env_cfg.py  shared YAM actions, observations, and scene settings
│   │   │   ├── yam_bimanual_env.py    YAM base environment and task factories
│   │   │   ├── *_manager_cfg.py       task scenes, resets, and termination conditions
│   │   │   └── *_manager.py           task progress and success checks
│   │   └── mimic/                     YAM adapters to the Isaac Lab Mimic API
│   │       ├── yam_mimic_env.py       shared YAM end-effector poses and inverse kinematics
│   │       ├── *_mimic_env_cfg.py     per-arm subtask definitions and timing
│   │       └── *_mimic_env.py         task object poses and subtask signals
│   ├── configs/
│   │   ├── defaults.yaml              shared sim / rendering / recording / randomization defaults
│   │   ├── tasks/*.yaml               task IDs, asset categories, spawn poses, and grasp settings
│   │   ├── robot/yam.yaml             YAM calibration: arm and camera poses, controller gains, grasp thresholds
│   │   ├── appearance.py              material settings and train/eval appearance splits
│   │   ├── profile.py                 load asset paths and task overrides for data workflows
│   │   ├── schema.py                  task configuration and observation modality validation
│   │   └── loader.py                  merges shared defaults and task YAML into a validated config
│   ├── datasets/                      portable dataset metadata and Hugging Face download helpers
│   ├── evaluation/                    batched policy evaluation
│   │   ├── assets.py                  discover and pair asset instances by task role
│   │   ├── worker.py                  run one asset selection across parallel environments
│   │   ├── protocol.py                score completed episodes and write their results
│   │   ├── observations.py            downsample RGB observations for policy input
│   │   ├── yam_policy_wrapper.py      adapt YAM observations, history, and action chunks for a model
│   │   ├── video.py                   record a video for each completed episode when requested
│   │   ├── overlays.py                capture reference placements and camera views
│   │   └── programs/
│   │       ├── scripted_policy.py     scripted policy for the three bundled pot and cooktop pairs
│   │       └── data/                  recorded wrist targets and gripper commands for the pot policy
│   ├── objects/                       rigid object builders and PhysX schemas
│   ├── rendering/                     OVRTX camera products, profiles, and optional backends
│   ├── domain_randomization/          material and lighting randomization
│   ├── teleoperation/                 shared simulator RPC follower and demonstration recorder
│   ├── sysid/                         arm fixtures and numerical methods for gain fitting
│   └── utils/
│       ├── task_creation.py           create_task_environment() constructs the task with gym.make
│       ├── mimic_*.py                joint targets, grasp correction, and MimicGen runtime helpers
│       ├── grasp.py                   grasp assists and the teleoperation grasp overlay
│       ├── perception.py              camera calibration and observations of masks, joints, and grippers
│       ├── recorders.py               HDF5 recorder and LeRobot v2 dataset writer
│       ├── replay.py                  state and action replay, batched rendering and resume checks
│       └── task_logic.py              task success checks and sparse reward
├── packages/
│   ├── joylo/                         JoyLo leader arms and JoyCon controls
│   │   └── scripts/
│   │       ├── calibrate_joints_yam.py  calibrate JoyLo joint signs and offsets
│   │       └── launch_joylo.py        connect JoyLo to the simulation follower
│   ├── robot_control/                 i2rt hardware support for YAM Leader and arm dynamics
│   └── simscale_teleop/               task and recording feedback shared by both leaders
└── scripts/                           simulation, data collection, and hardware entry points
    ├── launch_follower.py             run the shared simulation follower and demonstration recorder
    ├── run_yam_hardware.py            run the YAM Leader or measure physical arm dynamics
    ├── fit_sim_gains_isaaclab.py      fit simulation arm gains to timestamped recordings
    ├── download_data.py               fetch published recordings, assets, and LeRobot shards
    ├── precompute_asset_sizes.py      write each asset's asset_size.json (object placement)
    ├── replay_data.py                 replay recorded demos with cameras and domain randomization
    ├── mimic/
    │   ├── annotate_demos.py         mark subtask boundaries for MimicGen
    │   └── generate_dataset.py       generate state HDF5 and optional LeRobot datasets
    └── eval/
        ├── evaluate.py                evaluate a policy across selected assets and report success
        └── benchmark_eval_throughput.py  measure simulator rollout throughput
```

MimicGen uses the Isaac Lab Mimic generation loop. Its YAM and task adapters live in `simscale/envs/mimic/`, and its annotation and generation commands live in `scripts/mimic/`. Evaluation has its own policy runner and results writer in `simscale/evaluation/`.

### 8.2 Environment and Robot Architecture

**Figure 1. Task construction.** The entry scripts call `create_task_environment()`, which resolves settings for the task ID and execution mode, then calls Gymnasium with the selected assets. Annotation uses the Mimic task ID in `replay` mode. Generation uses the same ID in `mimicgen` mode. [Environment factory](simscale/utils/task_creation.py), [YAML precedence](simscale/configs/loader.py)

Reset events can sample initial object poses or use a pose schedule. State replay restores the poses from the recording. Material and lighting randomization are optional and configured separately from object placement.

<p align="center"><img src="media/overview.svg" width="640" alt="Entry scripts use a shared factory to resolve task settings and construct the registered environment through Gymnasium"></p>

- **Tune calibration and grasp detection.** Set shared values in the robot YAML. A task can override robot settings and choose the grasp target for each arm. [YAM calibration](simscale/configs/robot/yam.yaml), [Pot task settings](simscale/configs/tasks/put_pot_on_cooktop.yaml)
- **Add a task.** Define its YAML and environment classes, then register the Gymnasium ID. Add a Mimic variant for annotation and generation. [Defining a New Task](#72-defining-a-new-task)
- **Add a robot.** Supply its calibration, articulations, action layout, and an environment that binds the robot model to its scene. [Adding a New Embodiment](#73-adding-a-new-embodiment-robot)

**Figure 2. Robot model.** `Robot` builds one `Arm` per arm listed in the robot specification. `BimanualRobot` makes them available as `left_arm` and `right_arm`. On YAM, each arm has a two-finger gripper. When a task checks where a finger touches an object, `YamRobot` uses the finger-pad geometry from the task’s robot specification. [Robot and gripper classes](simscale/robot/robot.py), [BimanualRobot](simscale/robot/bimanual_robot.py), [YamRobot](simscale/robot/yam/yam.py), [RobotSpec](simscale/robot/spec.py)

<p align="center"><img src="media/robot_model.svg" width="640" alt="YamRobot class inheritance and the two arms, grippers, and fingers that make up the robot"></p>

**Figure 3. Pot environment inheritance.** `ManipulationEnv` adds recording APIs and pose schedules to Isaac Lab’s `ManagerBasedRLEnv`. The scene configuration builds the arms and cameras, and the action configuration declares six arm targets and one gripper target per side. At runtime, `YamBimanualEnv` binds `YamRobot` to that scene. [ManipulationEnv](simscale/envs/manipulation_env.py), [YAM scene](simscale/envs/yam_bimanual_scene.py), [Action terms](simscale/envs/tasks/yam_bimanual_env_cfg.py), [YamBimanualEnv](simscale/envs/tasks/yam_bimanual_env.py)

`PutPotOnCooktopManager` records a successful pick before it accepts a successful placement. The Mimic variant inherits from both this task class and `YamMimicEnv`, adding the interface used by DexMimicGen. [Pot success checks](simscale/envs/tasks/put_pot_on_cooktop_manager.py), [Pot Mimic environment](simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py)

<p align="center"><img src="media/env_layers.svg" width="640" alt="Base classes of PutPotOnCooktopManager and the behavior each class implements"></p>

## 9. Acknowledgments

We use [NVIDIA Isaac Sim and Isaac Lab](https://github.com/isaac-sim/IsaacLab) for simulation, sensors, and task environments, and [Isaac Lab Mimic](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_mimic) for demonstration generation. The recorder writes Parquet files and videos in the [LeRobot](https://github.com/huggingface/lerobot) dataset format. The HDRI lighting maps come from [Poly Haven](https://polyhaven.com/).

Our data generation builds on [MimicGen](https://arxiv.org/abs/2310.17596) and [DexMimicGen](https://arxiv.org/abs/2410.24185), which generate trajectories from human demonstrations. Our approach to domain randomization draws on [VIRAL](https://arxiv.org/abs/2511.15200) and [DoorMan](https://arxiv.org/abs/2512.01061).

We use the JoyLo teleoperator from [Behavior Robot Suite](https://arxiv.org/abs/2503.05652) to collect demonstrations. Its leader arms follow the [GELLO](https://arxiv.org/abs/2309.13037) design.

## 10. Citation

```bibtex
@misc{dai2026simscale,
  title={SimScale: Agentic Simulation Data Scaling for Sim-to-Real Policy Learning},
  author={Tianyuan Dai and Kevin Lin and Yunfan Jiang and Minghuan Liu and Junhong Xu and Justin Tran and Benjamin Nguyen and Yingrui Huang and Linxi Fan and Ajay Mandlekar and Yuke Zhu},
  year={2026},
  eprint={2611.41502},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.41502}
}
```

## 11. Contact

For questions, feel free to email [Tianyuan (Roger) Dai](https://rogerdai1217.github.io/) ([tydai@utexas.edu](mailto:tydai@utexas.edu)) or [Yuke Zhu](https://yukezhu.me/) ([yukez@cs.utexas.edu](mailto:yukez@cs.utexas.edu)).
