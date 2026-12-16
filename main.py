#!/usr/bin/env python3
"""
ARD (Autonomous RL Designer) reward refinement, as in Eureka. In every iteration:

  1. The LLM writes a batch of `compute_reward` methods for the task.
  2. Each one is trained with PPO, and scored by the task's `fitness_function`.
  3. The best one and its training summary go back to the LLM.

After the last iteration, the best reward of all iterations is trained again with
several seeds. The mean fitness is the final score.

    export OPENROUTER_API_KEY=...
    python main.py --refine --task cartpole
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


def resolve_task_config(task_name, tasks_repo):
    """Return the path of a task's ard_meta.yaml, which has the keys of taskconfig.yaml.

    ``task_name`` is the folder name (``cartpole``) or the ID (``Isaac-ARD-Cartpole-v0``).
    """
    tasks_repo = os.path.abspath(os.path.expanduser(tasks_repo))
    direct_root = os.path.join(tasks_repo, "source/ard_tasks/ard_tasks/tasks/direct")

    by_dir, by_id = {}, {}
    for d in sorted(os.listdir(direct_root)):
        meta_path = os.path.join(direct_root, d, "ard_meta.yaml")
        if not os.path.isfile(meta_path):
            continue
        task_id = (yaml.safe_load(open(meta_path)) or {}).get("task")
        by_dir[d] = meta_path
        if task_id:
            by_id[task_id] = (d, meta_path)

    if task_name in by_dir:
        return by_dir[task_name]
    if task_name in by_id:
        return by_id[task_name][1]

    available = ", ".join(f"{d} ({tid})" for tid, (d, _) in sorted(by_id.items())) or "(none)"
    raise FileNotFoundError(
        f"No ard_meta.yaml for task '{task_name}' in {direct_root}. "
        f"Available: {available}"
    )


def run_refinement(settings, task_cfg, refine_cfg, resume_dir=None):
    """Run the Eureka loop for one task, or continue the run in ``resume_dir``."""
    tasks_repo = settings["tasks_repo"]
    output_dir = resume_dir or os.path.join(
        os.path.expanduser(settings.get("output_dir", "./runs")),
        task_cfg["task"],
        datetime.now().strftime("%Y%m%d-%H%M%S"),
    )

    evaluator = RewardEvaluator(
        tasks_repo=tasks_repo,
        env_file_rel=task_cfg["env_file"],
        task=task_cfg["task"],
        runner=settings["runner"],
        output_dir=output_dir,
        build_root=settings.get("build_root"),
    )
    scorer = FitnessScorer()

    agent = EurekaAgent(
        task_description=task_cfg["description"],
        reward_template=evaluator.get_reward_template(),
        env_source=evaluator.get_env_source(),
        agent_config=refine_cfg.get("agent", {}),
    )

    iterations = int(refine_cfg.get("iteration", 1))
    num_eval = int(refine_cfg.get("num_eval", 1))
    base_seed = int(refine_cfg.get("base_seed", 0))
    max_workers = min(agent.samples, int(refine_cfg.get("max_workers", agent.samples)))
    warm_start = bool(refine_cfg.get("warm_start", False))

    warm_start_checkpoint = None  # the best checkpoint of the previous iteration
    history = RewardHistory(output_dir=output_dir)

    # A resumed run must have the same settings as the original one.
    run_identity = {
        "task": task_cfg["task"],
        "base_seed": base_seed,
        "sample": agent.samples,
        "warm_start": warm_start,
    }
    completed_iterations = 0
    if resume_dir:
        state = load_state(resume_dir)
        for key, value in run_identity.items():
            if state.get(key) != value:
                raise ValueError(
                    f"Cannot resume {resume_dir}: '{key}' is {value!r} now but was "
                    f"{state.get(key)!r} in the original run"
                )
        history.load_json()
        completed_iterations = int(state["completed_iterations"])
        agent.messages = state["messages"]
        warm_start_checkpoint = state.get("warm_start_checkpoint")
        if warm_start_checkpoint and not os.path.exists(warm_start_checkpoint):
            logger.warning(f"Warm-start checkpoint missing, cold-starting: {warm_start_checkpoint}")
            warm_start_checkpoint = None
        logger.info(
            f"Resuming {resume_dir}: {completed_iterations} iteration(s) done, "
            f"{len(history.all())} record(s) loaded"
        )

    def _save_progress(completed):
        history.save_json()
        save_state(output_dir, {
            **run_identity,
            "completed_iterations": completed,
            "warm_start_checkpoint": warm_start_checkpoint,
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
        if warm_start and warm_start_checkpoint:
            logger.info(f"Warm-starting from {warm_start_checkpoint}")
        evaluator.evaluate(
            run_records,
            checkpoint_path=warm_start_checkpoint if warm_start else None,
        )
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

        if warm_start and best.checkpoint_path:
            warm_start_checkpoint = best.checkpoint_path

        # --- 3. Give the best one and its training summary back to the LLM ---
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
        description="ARD reward-refinement pipeline", add_help=add_help
    )
    parser.add_argument("--refine", action="store_true",
                        help="Run LLM-based reward-function refinement")
    parser.add_argument("--settings", type=str, default="configs/settings.yaml",
                        help="Path to settings YAML")
    parser.add_argument("--task", type=str, default=None,
                        help="Registered task name (resolves its ard_meta.yaml in "
                             "settings.tasks_repo). Takes precedence over --taskconfig.")
    parser.add_argument("--taskconfig", type=str, default="configs/taskconfig.yaml",
                        help="Path to task configuration YAML (used if --task is omitted)")
    parser.add_argument("--refineconfig", type=str, default="configs/refineconfig.yaml",
                        help="Path to refinement configuration YAML")
    parser.add_argument("--warm-start", action="store_true",
                        help="Start each training from the best checkpoint of the previous "
                             "iteration (default: refineconfig.yaml's warm_start).")
    parser.add_argument("--resume", type=str, default=None, metavar="RUN_DIR",
                        help="Continue an interrupted refinement run stored in RUN_DIR "
                             "(e.g. runs/<task>/<timestamp>). Finished candidates are "
                             "not retrained.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    settings = load_yaml_config(args.settings)
    if args.task:
        taskconfig_path = resolve_task_config(args.task, settings["tasks_repo"])
    else:
        taskconfig_path = args.taskconfig
    task_cfg = load_yaml_config(taskconfig_path)

    if args.refine:
        refine_cfg = load_yaml_config(args.refineconfig)
        if args.warm_start:
            refine_cfg["warm_start"] = True
        run_refinement(settings, task_cfg, refine_cfg, resume_dir=args.resume)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
