# Comprehensive test

Commit both repos (ARD and ard-isaaclab-tasks) first, so that you know which code gave each result.

Small config for `configs/refineconfig.yaml`. The other settings stay the same:

```yaml
iteration: 2
num_eval: 2
runner:
  backend: local          # hpc in part 3
  max_iterations: 150     # epochs of one training (the full length of MASA is 8000, about 5 hours)
  timeout_seconds: 1800   # a training that hangs stops after 30 minutes
agent:
  sample: 2
```

## 1. Function test on this machine

- [ ] **Test 1: all 4 tasks with the real LLM.** About 1.5 hours together.
  - Cartpole (10 min)
  - Humanoid (13 min)
  - Shadow-Direct (22 min)
  - Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0 (42 min)

  OK if: every task has 6 trainings, and `reward_history.json` has no `tech_break` (a problem with the machine or the setup).

- [ ] **Test 2: Humanoid at full length.** Remove `max_iterations`, about 1.2 hours. Cartpole is too easy to show an improvement.

  OK if: the fitness clearly goes up during the trainings.

## 2. Feature test: stop and resume

- [ ] **Test 3: Cartpole, stop ARD, then use `--resume`.** Do it at these points:
  - Ctrl+C during a training
  - Ctrl+C during the final evaluation
  - the stop button of VS Code during a training
  - no stop: resume a finished run

  OK if: `docker ps` shows no training a few seconds after each stop, and `--resume` does not train a finished reward again.

## 3. HPC test

Run `python scripts/hpc_mount.py` in ard-isaaclab-tasks first (it needs your password), and set `backend: hpc`. Cartpole comes before MASA, because a problem then costs minutes, not hours.

- [ ] **Test 4: Cartpole.**

  OK if: 6 jobs, 6 results.

- [ ] **Test 5: Cartpole, Ctrl+C while the jobs wait or run.**

  OK if: `hpc-client jobs` shows them as cancelled.

- [ ] **Test 6: Cartpole, close the terminal while the jobs run, then use `--resume`.**

  OK if: it waits for the same job ids, and `hpc-client jobs` shows no second job for a reward.

- [ ] **Test 7: MASA with the same rewards as in test 1.** This makes a new run folder with the rewards of test 1, but without their results. ARD then trains them again and does not ask the LLM. Replace `20261226-190000` with the folder of test 1:

  ```bash
  cd runs/Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0
  python - 20261226-190000 same_rewards_hpc <<'EOF'
  import json, os, sys
  old, new = sys.argv[1:]
  keep = ("iteration", "index", "phase", "tag", "model", "temperature", "gen_seed", "raw_response", "reward_method")
  rewards = [r for r in json.load(open(f"{old}/reward_history.json")) if r["phase"] == "run"]
  state = json.load(open(f"{old}/run_state.json"))
  os.makedirs(new)
  json.dump([{k: r[k] for k in keep} for r in rewards], open(f"{new}/reward_history.json", "w"), indent=2)
  json.dump({**state, "completed_iterations": 0, "backend": "hpc"}, open(f"{new}/run_state.json", "w"), indent=2)
  EOF
  cd ../..
  python main.py --resume runs/Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0/same_rewards_hpc
  ```

  OK if: each reward has the same status, number of epochs and files as in test 1. Do not compare the fitness. The HPC has another GPU, so the numbers are never exactly the same, and MASA is still below 0.1 after 150 epochs.

- [ ] **Test 8: MASA at full length, without ARD and the LLM.** Do this before you make the `compute_reward` of MASA blank, because it needs the hand-written reward. In ard-isaaclab-tasks, with the seeds 42, 43 and 44:

  ```bash
  python scripts/hpc_train.py --task Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0 --headless --seed 42
  ```

  OK if: the local fitness curve is between the 3 HPC curves, or close to them. The local training is `baseline_result/masa_oai_pads_hold05_local_seed42_2026-12-15`, with fitness 1.7 at epoch 1000, 5.1 at 2000, 15.1 at 5000 and 17.0 at 8000.

## 4. Last test

- [ ] **Test 9: full Cartpole run on this machine.** `iteration: 5`, `sample: 16`, `num_eval: 5`, without `max_iterations`, about 2.3 hours.

  OK if: all 85 trainings succeed, as with the old code on 2026-12-25. Do not compare the fitness, because its formula changed on 2026-12-26.