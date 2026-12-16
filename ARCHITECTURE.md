# ARD architecture

ARD is the loop around an LLM and a training script. The tasks, the Docker image and the training itself are in [`ard-isaaclab-tasks`](../ard-isaaclab-tasks).

## One iteration

| Step | Code | What happens |
|---|---|---|
| 1 | `EurekaAgent.func_gen` | The LLM writes a batch of `compute_reward` methods. |
| 2 | `WorkspaceManager.build_codebase` | Makes a copy of the tasks repo for each reward, and puts the reward in (`reward_injection.py`). |
| 3 | `LocalRunner.run` | Runs `scripts/docker_train.py` of that copy. |
| 4 | `ResultProcessor.capture` | Finds the logs, and writes the summary for the LLM. |
| 5 | `FitnessScorer.select_best` | Reads the fitness, and selects the best reward. |
| 6 | `EurekaAgent.receive_feedback` | Gives that reward and its own summary to the LLM. |

`RewardEvaluator.evaluate` does steps 2 to 4 for one reward after the other. `run_refinement` in `main.py` is the loop.

As in Eureka, the messages to the LLM only contain the last best reward and its feedback, not the older ones. Different from Eureka: if all rewards of an iteration failed, the LLM gets the error of one of them.

## The contract with the tasks repo

**The reward.** ARD replaces only the `compute_reward` method of a task. It returns two things, as in Eureka: the total reward, and a dict with every component of it. ARD rejects a reward that does not return this pair before it starts a training.

**The components.** The method `_get_rewards` of the task logs each component to TensorBoard as `Episode/components_<name>`, and the total as `Episode/components_total`. So the LLM can see what each part of its reward did during the training. The details are in `ard_tasks/utils/reward_logging.py`.

**The score.** `fitness_function` is computed in `_get_dones`, from the state of the environment. ARD never changes that method, so the LLM can't change the score of its own reward. A component can't replace the score by its name either: all components have the prefix `components_`, and `FitnessScorer` only accepts the exact name.

**The training script.** ARD knows only three things about it: its arguments (the same as `train.py`), its exit code (0 = complete, 1 = the reward failed, other = tech break), and that it saves `logs/` in the current folder. `hpc_train.py` follows the same rules, so a new HPC runner only needs the same `run` method as `LocalRunner`.

## The summary for the LLM

rl_games logs about 30 values. Most of them say nothing about the reward, so the LLM gets only these: everything that the task logs (`Episode/...`), `episode_lengths/iter`, `rewards/iter`, `losses/entropy` and `info/last_lr`. The list is `SUMMARY_TAG_ALLOWLIST` in `src/evaluation/config.py`.

## Warm start

With `warm_start`, every training of an iteration continues from the best checkpoint of the previous iteration. rl_games also continues to count from the epoch of that checkpoint. So ARD adds this number to `runner.max_iterations`. Without `runner.max_iterations`, the training stops at the last epoch of the task, which can be very soon.

The final score with `num_eval` seeds always trains from zero.
