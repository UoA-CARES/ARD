#!/usr/bin/env python3
"""
ARD (Autonomous RL Designer) reward refinement, as in Eureka. In every iteration:

  1. The LLM writes a batch of `compute_reward` methods for the task.
  2. Each one is trained with PPO, and scored by the task's `fitness_function`.
  3. The best one and its training summary go back to the LLM.

After the last iteration, the best reward of all iterations is trained again with
several seeds. The mean fitness is the final score.

The task and all settings are in configs/refineconfig.yaml.

    export OPENROUTER_API_KEY=...
    python main.py
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import yaml
from tqdm import tqdm

from src.refinement.llm_agent import EurekaAgent
from src.evaluation import RewardEvaluator, FitnessScorer
from src.reward_history import RewardHistory, STATUS_GENERATED, STATUS_GEN_FAILED
from src.run_state import save_state, load_state

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_yaml_config(config_path):
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration: {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing {config_path}: {e}")
        raise


def run_refinement(task_cfg, refine_cfg, resume_dir=None):
    """Run the Eureka loop for one task, or continue the run in ``resume_dir``."""
    output_dir = resume_dir or os.path.join(
        os.path.expanduser(refine_cfg.get("output_dir", "./runs")),
        task_cfg["task"],
        datetime.now().strftime("%Y%m%d-%H%M%S"),
    )

    evaluator = RewardEvaluator(
        tasks_repo=refine_cfg["tasks_repo"],
        env_file_rel=task_cfg["env_file"],
        task=task_cfg["task"],
        runner=refine_cfg["runner"],
        output_dir=output_dir,
        build_root=refine_cfg.get("build_root"),
    )
    scorer = FitnessScorer()

    agent = EurekaAgent(
        task_description=task_cfg["description"],
        reward_template=evaluator.get_reward_template(),
        env_source=evaluator.get_env_source(),
        agent_config=refine_cfg.get("agent", {}),
        name_map=task_cfg.get("name_map"),
    )

    iterations = int(refine_cfg.get("iteration", 1))
    num_eval = int(refine_cfg.get("num_eval", 1))
    base_seed = int(refine_cfg.get("base_seed", 0))
    max_workers = min(agent.samples, int(refine_cfg.get("max_workers", agent.samples)))

    history = RewardHistory(output_dir=output_dir)

    # A resumed run must have the same settings as the original one.
    run_identity = {
        "task": task_cfg["task"],
        "base_seed": base_seed,
        "sample": agent.samples,
        "backend": refine_cfg["runner"].get("backend", "local"),
        "max_iterations": evaluator.max_iterations,
        "num_envs": evaluator.num_envs,
    }
    completed_iterations = 0
    if resume_dir:
        state = load_state(resume_dir)
        for key, value in run_identity.items():
            if state.get(key, value) != value:  # older runs did not save all of them
                raise ValueError(
                    f"Cannot resume {resume_dir}: '{key}' is {value!r} now but was "
                    f"{state.get(key)!r} in the original run"
                )
        history.load_json()
        completed_iterations = int(state["completed_iterations"])
        agent.messages = state["messages"]
        logger.info(
            f"Resuming {resume_dir}: {completed_iterations} iteration(s) done, "
            f"{len(history.all())} record(s) loaded"
        )

    def _save_progress(completed):
        history.save_json()
        save_state(output_dir, {
            **run_identity,
            "completed_iterations": completed,
            "messages": agent.messages,
        })

    evaluator.on_record_done = lambda record: history.save_json()
    if not resume_dir:
        _save_progress(0)

    for i in range(completed_iterations + 1, iterations + 1):
        logger.info(f"=== Refinement iteration {i}/{iterations} ===")

        # --- 1. Ask the LLM for a batch of rewards ---
        def _generate(k):
            tag = f"iter{i}_run_{k}"
            gen_seed = base_seed + i * 1000 + k
            if any(r.index == k for r in history.for_iteration(i, phase="run")):
                return  # generated before a --resume
            try:
                method, raw = agent.func_gen(agent.messages, seed=gen_seed)
                history.new_record(
                    iteration=i, index=k, phase="run", tag=tag,
                    model=agent.model, temperature=agent.temperature,
                    gen_seed=gen_seed,
                    reward_method=method, raw_response=raw, status=STATUS_GENERATED,
                )
            except RuntimeError as e:
                logger.error(f"[{tag}] generation failed: {e}")
                history.new_record(
                    iteration=i, index=k, phase="run", tag=tag,
                    model=agent.model, temperature=agent.temperature,
                    gen_seed=gen_seed,
                    gen_error=str(e), status=STATUS_GEN_FAILED,
                )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(tqdm(
                executor.map(_generate, range(agent.samples)),
                total=agent.samples,
                desc=f"iter {i}: generating rewards",
            ))

        history.save_json()
        run_records = history.for_iteration(i, phase="run")

        # --- 2. Train them and select the best one ---
        logger.info(f"Evaluating {sum(r.has_method for r in run_records)} candidate(s)")
        evaluator.evaluate(run_records)
        
        # --- 3. Give the best one and its training summary back to the LLM ---
        scorer.score_all(run_records)
        best = scorer.select_best(run_records)

        if best is None:
            logger.error("No candidate trained successfully; requesting a rewrite")
            # Tell the LLM why one of them failed. A tech break is not the fault of the
            # reward, so if there is nothing else, the LLM gets the same messages again.
            failed = [r for r in run_records if r.raw_response and r.status != "tech_break"]
            if failed:
                # the first one with a known reason, otherwise the first one
                seed_record = min(failed, key=lambda r: r.eval_error is None)
                logger.error(f"Reporting the failure of {seed_record.tag} to the LLM")
                feedback = agent.receive_feedback(
                    seed_record.raw_response, failure_msg=seed_record.eval_error
                )
                history.update(seed_record, feedback_text=feedback)
            _save_progress(i)
            continue

        logger.info(f"Best candidate idx={best.index} fitness={best.fitness:.4f}")

        feedback = agent.receive_feedback(
            best.raw_response, summary_path=best.summary_path
        )
        history.update(best, feedback_text=feedback)
        _save_progress(i)

    logger.info("Refinement loop complete")

    # --- Final score: train the best reward of all iterations with num_eval seeds ---
    best = scorer.select_best([r for r in history.all() if r.phase == "run"])
    if best is None:
        logger.error("No candidate trained successfully in any iteration; skipping eval")
        return history

    logger.info(
        f"=== Eval phase: re-training {best.tag} (fitness {best.fitness:.4f}) "
        f"on {num_eval} seed(s) ==="
    )
    # After a --resume, some of them can already exist.
    existing_eval = {r.tag: r for r in history.for_iteration(best.iteration, phase="eval")}
    eval_records = [
        existing_eval.get(f"{best.tag}_eval_{k}") or history.new_record(
            iteration=best.iteration, index=k, phase="eval",
            tag=f"{best.tag}_eval_{k}",
            seed=base_seed + k + 1, model=best.model, temperature=best.temperature,
            reward_method=best.reward_method, raw_response=best.raw_response,
            status=STATUS_GENERATED,
        )
        for k in range(num_eval)
    ]
    evaluator.evaluate(eval_records)
    scorer.score_all(eval_records)
    values, mean, std = scorer.summarise(eval_records)
    logger.info(
        f"Eval fitness over {len(values)}/{num_eval} seed(s): "
        f"mean={mean:.4f} std={std:.4f} "
        f"[{', '.join(f'{v:.4f}' for v in values)}]"
    )
    history.save_json()
    return history


def build_parser(add_help=True):
    """Separate from main(), so that a multi-seed script can use the same arguments."""
    parser = argparse.ArgumentParser(
        description="ARD reward-refinement pipeline", add_help=add_help, allow_abbrev=False
    )
    parser.add_argument("--resume", type=str, default=None, metavar="RUN_DIR",
                        help="Continue an interrupted refinement run stored in RUN_DIR "
                             "(e.g. runs/<task>/<timestamp>). Finished candidates are "
                             "not retrained.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    refine_cfg = load_yaml_config("configs/refineconfig.yaml")
    tasks_repo = os.path.expanduser(refine_cfg["tasks_repo"])
    task_cfg = load_yaml_config(os.path.join(tasks_repo, refine_cfg["ard_meta"]))
    run_refinement(task_cfg, refine_cfg, resume_dir=args.resume)


if __name__ == "__main__":
    main()
