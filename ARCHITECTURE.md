# ARD architecture

ARD is the loop around an LLM and a training script. The tasks, the Docker image and the training itself are in [`ard-isaaclab-tasks`](../ard-isaaclab-tasks).

## One iteration

| Step | Code | What happens |
|---|---|---|
| 1 | `EurekaAgent.func_gen` | The LLM writes a batch of `compute_reward` methods. |
| 2 | `WorkspaceManager.build_codebase` | Makes a copy of the tasks repo for each reward, and puts the reward in (`reward_injection.py`). |
| 3 | `Runner.run` | Runs `scripts/docker_train.py` or `scripts/hpc_train.py` of that copy. |
| 4 | `ResultProcessor.capture` | Finds the logs, and writes the summary for the LLM. |
| 5 | `FitnessScorer.select_best` | Reads the fitness, and selects the best reward. |
| 6 | `EurekaAgent.receive_feedback` | Gives that reward and its own summary to the LLM. |

`RewardEvaluator.evaluate` does steps 2 to 4 for one reward after the other, or on the HPC for several rewards at the same time (one thread for each). `run_refinement` in `main.py` is the loop.

As in Eureka, the messages to the LLM only contain the last best reward and its feedback, not the older ones. Different from Eureka: if all rewards of an iteration failed, the LLM gets the error of one of them.

## The contract with the tasks repo

**The reward.** ARD replaces only the `compute_reward` method of a task. It returns two things, as in Eureka: the total reward, and a dict with every component of it. ARD rejects a reward that does not return this pair before it starts a training.

**The components.** The method `_get_rewards` of the task logs each component to TensorBoard as `Episode/components_<name>`, and the total as `Episode/components_total`. So the LLM can see what each part of its reward did during the training. The details are in `ard_tasks/utils/reward_logging.py`.

**The score.** `fitness_function` is computed in `_get_dones`, from the state of the environment. ARD never changes that method, so the LLM can't change the score of its own reward. A component can't replace the score by its name either: all components have the prefix `components_`, and `FitnessScorer` only accepts the exact name.

**The training script.** ARD knows only three things about it: its arguments (the same as `train.py`), its exit code (0 = complete, 1 = the reward failed, other = tech break), and that it saves `logs/` in the current folder. `hpc_train.py` follows the same rules, so `Runner` uses both scripts in the same way.

**The HPC job.** `hpc_train.py` only waits for its job, so the job continues if the script ends too early. `Runner` finds the job id in `run.log`, the printed text of the script, and starts the script again with `--job_id`. So this log is the only state that a retry or `--resume` needs. A new job is submitted only if there is no job yet, or if the old one can't give results anymore. After Ctrl+C, `Runner` cancels the job with the `hpc-client` package.

## The summary for the LLM

rl_games logs about 30 values. Most of them say nothing about the reward, so the LLM gets only these: everything that the task logs (`Episode/...`), `episode_lengths/iter`, `rewards/iter`, `losses/entropy` and `info/last_lr`. The list is `SUMMARY_TAG_ALLOWLIST` in `src/evaluation/config.py`.
