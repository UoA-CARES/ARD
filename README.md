# ARD (Autonomous RL Designer)

ARD is an LLM-driven reward-design pipeline for reinforcement learning in NVIDIA Isaac Lab. You describe a task in plain language, an LLM proposes reward functions, ARD trains each one with PPO and scores it on a fixed evaluation metric, then feeds the results back to the LLM so it can improve the next batch. This is an Eureka-style loop: it searches for a reward that actually solves the task.

The tasks and the training scripts are in a second repo, [`ard-isaaclab-tasks`](../ard-isaaclab-tasks). ARD itself does not need Isaac Lab.

> **HPC:** the HPC support is removed for now. It will come back with the new `scripts/hpc_train.py` of `ard-isaaclab-tasks`.

## How the loop works

In every iteration:

1. **Generate.** The LLM writes `sample` versions of the task's `compute_reward` method. Each one returns the total reward, and a dict with every reward component.
2. **Train.** For each version, ARD makes a copy of `ard-isaaclab-tasks`, puts the reward in, and runs `scripts/docker_train.py` of that copy. This happens one at a time, on this machine.
3. **Score.** The score of a reward is the highest `fitness_function` value in its training. This metric belongs to the task, so the LLM can't change it.
4. **Give feedback.** The LLM gets its best reward and the summary of that training: how every reward component, the fitness and some training values changed. If all rewards failed, it gets one of them and the error text.

After the last iteration, the best reward of all iterations is trained again with `num_eval` seeds. The mean fitness is its final score. So the number of trainings is `iteration * sample + num_eval`.

[`ARCHITECTURE.md`](ARCHITECTURE.md) explains the design.

## Setup

1. Do the [Docker setup](../ard-isaaclab-tasks/README.md#docker-running) of `ard-isaaclab-tasks`.
2. Install the Python packages (Python 3.10 or newer):

   ```bash
   pip install -r requirements.txt
   ```

3. Set `tasks_repo` in `configs/settings.yaml` to your `ard-isaaclab-tasks` folder.
4. Add your LLM key to `~/.bashrc`, then open a new terminal:

   ```bash
   export OPENROUTER_API_KEY=...
   ```

## Running

```bash
python main.py --refine --task cartpole
```

`--task` is the folder name or the ID of any task with an `ard_meta.yaml`:

| `--task` | Task ID |
|---|---|
| `cartpole` (fast, for a first test) | `Isaac-ARD-Cartpole-v0` |
| `humanoid` | `Isaac-ARD-Humanoid-Direct-v0` |
| `shadow_hand` | `Isaac-ARD-Repose-Cube-Shadow-Direct-v0` |
| `shadow_hand_vision` | `Isaac-ARD-Repose-Cube-Shadow-Vision-Direct-v0` |
| `masa_hand` | `Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0` |

Other arguments:

| Argument | Description |
|---|---|
| `--resume <run_dir>` | Continue a stopped run, for example `runs/Isaac-ARD-Cartpole-v0/20260831-142300`. Finished trainings and LLM answers are used again. `task`, `base_seed`, `sample` and `warm_start` must be the same as before. |
| `--warm-start` | Start each training from the best checkpoint of the previous iteration. This is not in Eureka, and off by default. |
| `--settings`, `--refineconfig`, `--taskconfig` | Use other config files. `--taskconfig` is only used without `--task`. |

## Configuration

| File | What it sets |
|---|---|
| `configs/settings.yaml` | Paths, the time limit of a training, and arguments for the training script. |
| `configs/refineconfig.yaml` | The loop (`iteration`, `num_eval`, `base_seed`) and the LLM (`model`, `sample`, `temperature`). |
| `configs/taskconfig.yaml` | The task if you don't use `--task`. |

## When a training fails

| Result | What ARD does |
|---|---|
| The reward function failed (exit code 1) | Saves the error text. If all rewards of the iteration failed, the LLM gets the error text of one of them. |
| Tech break: a problem with Docker, the GPU or the setup (exit code 2 or other) | Starts the training again, up to 3 times in total. The LLM is not told, because the reward is not the reason. |
| `timeout_seconds` is over | Stops the training and continues with the next one. |

## Output

A run is saved in `runs/<task>/<timestamp>/`:

- `reward_history.json`: every reward with its code, status, fitness, error and feedback.
- `run_state.json`: the state for `--resume`.
- `<candidate>/`, for example `iter1_run_0/`: the logs and checkpoints of one training. The printed text is in `local_run.log`, and the summary for the LLM is in `training_record/training_summary.txt` of the rl_games run folder.

The code of each candidate is in `runs/_codebases/`.

## Repository layout

```
main.py                      the command line and the Eureka loop
configs/                     settings, see above
src/
  reward_history.py          the record of every reward, saved as JSON
  run_state.py               the state for --resume
  refinement/                the LLM side: prompts and reward generation
  evaluation/                trains and scores the rewards
  vlm/                       test of a vision model that judges videos (not in the loop yet)
```
