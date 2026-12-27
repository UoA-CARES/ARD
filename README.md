# ARD (Autonomous RL Designer)

ARD is an LLM-driven reward-design pipeline for reinforcement learning in NVIDIA Isaac Lab. You describe a task in plain language, an LLM proposes reward functions, ARD trains each one with PPO and scores it on a fixed evaluation metric, then feeds the results back to the LLM so it can improve the next batch. This is an Eureka-style loop: it searches for a reward that actually solves the task.

The tasks and the training scripts are in a second repo, [`ard-isaaclab-tasks`](../ard-isaaclab-tasks). ARD itself does not need Isaac Lab.

## How the loop works

In every iteration:

1. **Generate.** The LLM writes `sample` versions of the task's `compute_reward` method. Each one returns the total reward, and a dict with every reward component.
2. **Train.** For each version, ARD makes a copy of `ard-isaaclab-tasks`, puts the reward in, and runs a training script of that copy: `scripts/docker_train.py` on this machine, one at a time, or `scripts/hpc_train.py` on the CARES HPC, several at the same time.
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

3. Set `tasks_repo` in `configs/refineconfig.yaml` to your `ard-isaaclab-tasks` folder.
4. Add your LLM key to `~/.bashrc`, then open a new terminal:

   ```bash
   export OPENROUTER_API_KEY=...
   ```

## Running

```bash
python main.py
```

This starts a run with the settings in [`configs/refineconfig.yaml`](configs/refineconfig.yaml). There, `ard_meta` selects the task. It is the path of the task's `ard_meta.yaml` in `tasks_repo`, for example `source/ard_tasks/ard_tasks/tasks/direct/cartpole/ard_meta.yaml` (fast, good for a first test).

To continue a stopped run, give its folder:

```bash
python main.py --resume runs/Isaac-ARD-Cartpole-v0/20260831-142300
```

Finished trainings (exit code 0 or 1, see below) and LLM answers are used again. The task, `base_seed`, `sample`, `backend`, `max_iterations` and `num_envs` must be the same as before.

## Training on the HPC

1. Do the [HPC setup](../ard-isaaclab-tasks/README.md#hpc-running) of `ard-isaaclab-tasks`. Install its `hpc-client` in the Python environment of ARD.
2. Set `backend: hpc` in the `runner` block of `configs/refineconfig.yaml`, then run `python main.py` as before.

ARD logs in to the HPC and checks the NAS (the network disk of the HPC) at the start. If the NAS is not mounted, `sudo` asks for the password of your computer at this moment, not later.

ARD submits up to `hpc_jobs` jobs at the same time. The HPC allows 50 jobs per user, and all your ARD runs count together. Keep `timeout_seconds` at 86400 (24 hours) or less, because the HPC runs only a few longer jobs of one user at the same time. This command shows the last line of every job, for example `queued` or `running`:

```bash
tail -n 1 runs/<task>/<timestamp>/*/run.log
```

Ctrl+C stops ARD and cancels its HPC jobs, the running and the waiting ones. If the HPC does not answer, ARD shows the commands to cancel them yourself. `--resume` submits new jobs, and removes the files of the cancelled ones from the NAS.

If ARD ends in another way, for example after an error or in a closed terminal, its jobs continue. Then `--resume` waits for the same jobs again. `hpc-client jobs` lists all your jobs, and `hpc-client cancel <job_id>` cancels one.

Vision tasks and `--track` do not work on the HPC, see the README of `ard-isaaclab-tasks`.

## Configuration

`configs/refineconfig.yaml` has all settings:

| Setting | What it sets |
|---|---|
| `tasks_repo`, `ard_meta` | Where the tasks are, and which one to use. |
| `iteration`, `num_eval`, `base_seed`, `max_workers` | The loop. |
| `output_dir`, `build_root` | Where the results and the code of the candidates are saved. |
| `runner` | Train on this machine or on the HPC, the time limit of a training, and arguments for the training script. |
| `agent` | The LLM that writes the rewards. |
| `vlm` | The vision model. Only `src/vlm/` uses it. |

## When a training fails

| Result | What ARD does |
|---|---|
| The reward function failed (exit code 1) | Saves the error text. If all rewards of the iteration failed, the LLM gets the error text of one of them. |
| Tech break: a problem with Docker, the GPU or the setup (exit code 2 or other) | Starts the training again, up to 3 times in total. The LLM is not told, because the reward is not the reason. |
| `timeout_seconds` is over | Stops the training and continues with the next one. |
| HPC only: no job can be started, or the results do not arrive | Waits 5 minutes and tries again, up to 3 times in total. It never submits a second job if the first one can still give results. If it does not work, ARD stops. Continue later with `--resume`. If the results of a job are lost, delete the folder of its candidate first, then ARD submits a new job. |
| HPC only: somebody else cancelled the job | ARD stops, so that it does not submit the job again. `--resume` submits a new one. |

## Output

A run is saved in `runs/<task>/<timestamp>/`:

- `reward_history.json`: every reward with its code, status, fitness, error and feedback.
- `run_state.json`: the state for `--resume`.
- `<candidate>/`, for example `iter1_run_0/`: the logs and checkpoints of one training. The printed text is in `run.log` (HPC: in `logs/hpc/<job_id>.log`, and `run.log` has the text of `hpc_train.py`), and the summary for the LLM is in `training_record/training_summary.txt` of the rl_games run folder.

The code of each candidate is in `runs/_codebases/<task>/<timestamp>/`. Nothing deletes it (about 2 MB for each candidate).

## Repository layout

```
main.py                      the command line and the Eureka loop
configs/refineconfig.yaml    all settings
src/
  reward_history.py          the record of every reward, saved as JSON
  run_state.py               the state for --resume
  refinement/                the LLM side: prompts and reward generation
  evaluation/                trains and scores the rewards
  vlm/                       test of a vision model that judges videos (not in the loop yet)
```
