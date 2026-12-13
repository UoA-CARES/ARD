#!/usr/bin/env python3
"""
Entry point for the ARD (Autonomous RL Designer) reward-refinement pipeline.

Stage 2 — Automated reward refinement (Eureka-style):
  1. An LLM proposes complete `compute_reward` methods for an ard-isaaclab-tasks env,
     each returning (total_reward, reward_components).
  2. Each candidate is spliced into a fresh copy of the task repo (AST injection)
     and built + run as a local docker job (PPO / rl_games), one at a time.
  3. Finished jobs are scored by the task's fixed `fitness_function` metric; the
     best candidate is re-trained `num_eval` times to de-noise its score, its
     checkpoint carried into the next iteration (warm-starting), and its
     training summary fed back to the LLM for the next round.

Usage:
    export OPENROUTER_API_KEY=...            # LLM key
    python main.py --refine                       # uses configs/taskconfig.yaml
    python main.py --refine --task cartpole        # by dir name; or --task Isaac-ARD-Humanoid-v0
    python main.py --refine --taskconfig configs/taskconfig.yaml \
                   --settings configs/settings.yaml --refineconfig configs/refineconfig.yaml
"""

import os
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from typing import Optional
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

# VLM critic settings that change what score a candidate gets. A resumed run must
# match the original on all of them, or scores across iterations aren't comparable.
VLM_IDENTITY_KEYS = ("model", "camera_angle", "as_images", "sample_rate", "frame_cap", "temperature", "video_length")


def load_yaml_config(config_path):
    """Safely load a YAML configuration file."""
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
    """Resolve a task selector to its ard_meta.yaml path inside tasks_repo.

    Each task directory under ``source/ard_tasks/ard_tasks/tasks/direct/<dir>/``
    carries an ``ard_meta.yaml`` with the same keys as configs/taskconfig.yaml.
    ``task_name`` may be either the directory name (e.g. ``locomotion``) or the
    registered task ID (e.g. ``Isaac-ARD-Humanoid-v0``).
    """
    tasks_repo = os.path.abspath(os.path.expanduser(tasks_repo))
    direct_root = os.path.join(tasks_repo, "source/ard_tasks/ard_tasks/tasks/direct")

    # Map both the directory name and the registered task ID to each meta file.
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

def build_additional_task_context(evaluator, task_cfg) -> str:
    """
    Builds the additional cfg task context for the LLM. This is the environment configuration and any other task-specific configuration files that are needed for the LLM to understand the task.
    """
    sections = [
        f"File `{os.path.basename(path)}`:\n{evaluator.get_additional_cfg_sources(path)}"
        for path in task_cfg.get("additional_cfg_files", [])
    ]
    if not sections:
        return ""
    return "Below are the additional task configuration files:\n\n" + "\n\n".join(sections)

def get_vlm_feedback(evaluator, record, task_cfg, refine_cfg, save=None) -> Optional[dict]:
    """
    Get feedback from the VLM module for a reward candidate.

    Recording and the VLM call are separate resumable stages: videos already on
    disk are reused, and only the failed stage is retried. Neither stage touches
    ``record.status``, which describes the training job alone.

    Args:
        evaluator: The RewardEvaluator instance.
        record: A candidate record from the refinement loop.
        task_cfg: The task configuration dictionary.
        refine_cfg: The refinement configuration dictionary.
        save: Optional callable to persist progress after recording.

    Returns:
        The feedback dictionary from the VLM module, or None if feedback is not available.
    """

    from src.vlm import VLM

    # Check if the candidate has a valid summary path for feedback
    if not record.summary_path or not os.path.exists(record.summary_path):
        logger.warning("Best candidate's summary path is not available for VLM feedback.")
        return None

    agent_config=refine_cfg.get("vlm", {})
    record.video_length = agent_config.get("video_length", 200)  # Default to 200 steps if not specified

    # Get the task desc and any task-specific information for the VLM
    task_description = task_cfg["description"]
    task_specific_information = task_cfg.get("task_specific_instruction", "")

    # Get the requested camera angle
    camera_angle = agent_config.get("camera_angle", 0)
    target_suffix = f"camera_{camera_angle}.mp4"

    max_video_attempts = int(agent_config.get("max_video_attempts", 2))

    try:
        # --- Stage: record videos (skipped if a previous attempt left them on disk)
        if record.videos_done:
            video_paths = record.video_paths
        else:
            if record.video_attempts >= max_video_attempts:
                record.video_error = f"gave up after {record.video_attempts} recording attempt(s)"
                logger.error(f"[{record.tag}] {record.video_error}")
                return None
            record.video_attempts += 1
            video_paths = evaluator.record_videos(record) or []
            record.video_paths = video_paths
            # Persist before the (slow) VLM call so a crash there keeps the videos.
            if save:
                save()

        # Search for the video path ending with the target suffix
        video_path = next(
            (path for path in video_paths if path.endswith(target_suffix)), None
        )
        if video_path is None:
            if video_paths:
                # Recorded, but not the camera we want: clear the paths so the next
                # attempt re-records instead of videos_done skipping it forever.
                record.video_error = f"no {target_suffix} among recorded videos"
                record.video_paths = None
            logger.warning(f"[{record.tag}] video '{target_suffix}' not available: {record.video_error}")
            return None

        # Initialise VLM
        vlm = VLM(
            video_path=video_path,
            task_description=task_description,
            task_specific_information=task_specific_information,
            agent_config=agent_config,
            seed=record.seed,
        )
        feedback = vlm.send_input_to_vlm()
    except Exception as e:
        logger.error(f"Error during VLM feedback: {e}")
        record.vlm_error = str(e)
        return None

    vlm.save_vlm_feedback(feedback["reasoning"], os.path.dirname(record.summary_path))  # Save feedback to the same directory as training_summary.txt
    return feedback

def run_refinement(settings, task_cfg, refine_cfg, resume_dir=None):
    """Run the Eureka refinement loop for one task.

    If ``resume_dir`` is given, continue the run stored there: finished
    candidates are not retrained and completed iterations are not repeated.
    """
    tasks_repo = settings["tasks_repo"]
    # Timestamped per-execution directory: re-running a task must not delete the
    # previous execution's logs/checkpoints (each job rmtree's its own work_dir)
    # nor overwrite its reward_history.json.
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
        additional_cfg=build_additional_task_context(evaluator, task_cfg),
    )

    iterations = int(refine_cfg.get("iteration", 1))
    num_eval = int(refine_cfg.get("num_eval", 1))
    base_seed = int(refine_cfg.get("base_seed", 0))
    max_workers = min(agent.samples, int(refine_cfg.get("max_workers", agent.samples)))
    warm_start = bool(refine_cfg.get("warm_start", False))
    # vlm_feedback (VLM-aware selection + feedback) needs VLM scores, so it
    # always turns on recording + scoring; record_and_score_videos alone only
    # records and scores, without changing selection or feedback.
    vlm_feedback = bool(refine_cfg.get("vlm_feedback", False))
    record_and_score = vlm_feedback or bool(refine_cfg.get("record_and_score_videos", False))
    logger.info(f"vlm_feedback={vlm_feedback} record_and_score_videos={record_and_score}")

    # Checkpoint of the previous iteration's best candidate; None means cold
    # start (always true for iteration 1, since there is no previous best yet).
    warm_start_checkpoint = None

    # The single source of truth: every candidate's generation -> evaluation ->
    # judgement -> feedback lifecycle is recorded here, and it is thread-safe so
    # the generation fan-out below can register records concurrently.
    history = RewardHistory(output_dir=output_dir)

    # Settings that must match between the original run and a resumed one.
    # Resume is only for recovering from an outage or accidental cancel, so every
    # setting that changes a candidate's VLM score is locked too; operational
    # ones (timeouts, retry caps, logging) may still change.
    vlm_cfg = refine_cfg.get("vlm", {})
    run_identity = {
        "task": task_cfg["task"],
        "base_seed": base_seed,
        "sample": agent.samples,
        "warm_start": warm_start,
        "vlm_feedback": vlm_feedback,
        "record_and_score_videos": record_and_score,
        "vlm_margin": refine_cfg.get("vlm_margin", 0.1),
        "vlm": {k: vlm_cfg.get(k) for k in VLM_IDENTITY_KEYS},
    }
    completed_iterations = 0
    if resume_dir:
        state = load_state(resume_dir)
        missing = [key for key in run_identity if key not in state]
        if missing:
            raise ValueError(
                f"Cannot resume {resume_dir}: it predates resume checks for "
                f"{missing} and can't be resumed safely"
            )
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
        """Persist history and run state. Called after each step so a crash loses little."""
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

        # --- Generation phase: propose a batch of candidates -----------------
        # func_gen is a network-bound LLM call, so fan the samples out across
        # threads (the GIL is released during I/O). Threads only read
        # agent.messages (mutated later by receive_feedback) and each registers
        # its own record by index, so correctness no longer relies on ordering.
        def _generate(k):
            tag = f"iter{i}_run_{k}"
            # Distinct seed per candidate so the batch explores varied reward
            # designs instead of collapsing to one (identical prompts alone can
            # return identical completions under provider-side determinism).
            gen_seed = base_seed + i * 1000 + k
            # Resume: this candidate was already generated before the crash. Keep
            # its code instead of paying for a new LLM call.
            if any(r.index == k for r in history.for_iteration(i, phase="run")):
                return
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

        # Save the generated code now, before any training starts. Otherwise a
        # crash before the first candidate finishes would lose it and cost new LLM calls.
        history.save_json()
        run_records = history.for_iteration(i, phase="run")

        # --- Run phase: dispatch + capture (evaluator), then judge (scorer) --
        logger.info(f"Evaluating {sum(r.has_method for r in run_records)} candidate(s)")
        if warm_start and warm_start_checkpoint:
            logger.info(f"Warm-starting from {warm_start_checkpoint}")
        evaluator.evaluate(
            run_records,
            checkpoint_path=warm_start_checkpoint if warm_start else None,
        )

        # Record + VLM-score every candidate (only if record_and_score_videos, which
        # vlm_feedback implies). Off by default: needs local docker + GPU and makes
        # one paid VLM call per candidate.
        for record in (run_records if record_and_score else []):
            if record.vlm_done:
                continue  # Resume: VLM feedback already exists for this candidate
            vlm_feedback = get_vlm_feedback(
                evaluator, record, task_cfg, refine_cfg, save=history.save_json
            )
            if vlm_feedback:
                logger.info(f"VLM feedback received for record {record.index}:\n{vlm_feedback}")
                record.vlm_response = vlm_feedback["reasoning"]  # Store the VLM feedback in the record
                record.vlm_score = vlm_feedback["score"]  # Store the VLM score in the record
            else:
                logger.info(f"No VLM feedback received for record {record.index}.")
            # Persist per candidate so a crash loses at most the one in flight.
            history.save_json()


        scorer.score_all(run_records)
        if refine_cfg.get("vlm_feedback", False):
            logger.info("Selecting best candidate using VLM scoring with margin")
            best = scorer.select_best_vlm(run_records, margin=refine_cfg.get("vlm_margin", 0.1))  # Use VLM scoring with margin
        else:
            logger.info("Selecting best candidate using fitness scoring only")
            best = scorer.select_best(run_records)  # Use fitness scoring only

        if best is None:
            logger.error("No candidate trained successfully; requesting a rewrite")
            # Show the LLM one failed candidate's code together with the reason that
            # same candidate failed. Prefer a record that actually carries a reason:
            # a candidate rejected at injection has a precise one ("must return a
            # (total_reward, reward_components) pair"), which is exactly what a batch
            # that all failed the same contract check needs to be told. Without it the
            # next iteration repeats the mistake, and every remaining iteration with it.
            seed_record = next(
                (r for r in run_records if r.raw_response and r.eval_error), None
            ) or next((r for r in run_records if r.raw_response), None)
            failure_msg = seed_record.eval_error if seed_record else None
            if failure_msg:
                logger.error(f"Failure reported to the LLM: {failure_msg}")
            feedback = agent.receive_feedback(
                seed_record.raw_response if seed_record else "",
                summary_path=None,
                failure_msg=failure_msg,
            )
            if seed_record:
                history.update(seed_record, feedback_text=feedback)
            _save_progress(i)
            continue

        logger.info(f"Best candidate idx={best.index} fitness={best.fitness:.4f}")

        # --- Feedback phase: fold the outcome back into the conversation -----
        # The summary must come from the run that was scored: the LLM is shown
        # its own code next to that same run's numbers. Pairing the code with a
        # different training run (a re-train on another seed) would describe two
        # different trajectories and make the reflection misleading.
        # Today only the winner is fed back; because the history retains every
        # candidate with its summary, feeding the whole batch back later is just
        # a different read of `run_records` — no structural change needed.
        if refine_cfg.get("vlm_feedback", False) and best.vlm_response:
            logger.info("vlm_feedback is enabled; merging VLM feedback with LLM feedback")
            feedback = agent.receive_feedback(
                best.raw_response, summary_path=best.summary_path, vlm_feedback=best.vlm_response
            )
        else:
            logger.info("vlm_feedback is disabled; using only LLM feedback")
            feedback = agent.receive_feedback(
                best.raw_response, summary_path=best.summary_path
            )
        logger.info(f"Successfully merged feedback for candidate idx={best.index}")
        history.update(best, feedback_text=feedback)
        _save_progress(i)

    logger.info("Refinement loop complete")

    # --- Eval phase: score the run's best reward over num_eval seeds ---------
    # Once, after the search, on the best candidate of *all* iterations. Running
    # it per iteration would spend the multi-seed budget re-training local bests
    # that a later iteration discards, and still leave the final winner scored by
    # a single seed. `select_best` over every run record marks that winner (and
    # only it) as `selected_best` in the history.
    if refine_cfg.get("vlm_feedback", False):
        logger.info("Selecting best candidate for evaluation using VLM scoring with margin")
        best = scorer.select_best_vlm([r for r in history.all() if r.phase == "run"], margin=refine_cfg.get("vlm_margin", 0.1))  # Use VLM scoring with margin
    else:
        logger.info("Selecting best candidate for evaluation using fitness scoring only")
        best = scorer.select_best([r for r in history.all() if r.phase == "run"])  # Use fitness scoring only

    if best is None:
        logger.error("No candidate trained successfully in any iteration; skipping eval")
        return history

    logger.info(
        f"=== Eval phase: re-training {best.tag} (fitness {best.fitness:.4f}) "
        f"on {num_eval} seed(s) ==="
    )
    # On resume, reuse eval records from the previous run (matched by tag) so the
    # evaluator skips the ones that already finished.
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
    """The command line.

    Factored out of main() so scripts/run_seeds.py can reuse this exact flag set
    (as a `parents=` parser, hence `add_help`) and forward every one of these
    flags to each per-seed main.py call — a new flag added here is picked up by
    the sweep driver with no change on its side.
    """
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
                        help="Resume each iteration from the previous iteration's "
                             "de-noised winner instead of random weights (default: "
                             "false, or refineconfig.yaml's warm_start).")
    parser.add_argument("--vlm", action="store_true",
                        help="Use VLM scores for candidate selection and add the VLM "
                             "critique to the LLM feedback. Implies --record-and-score.")
    parser.add_argument("--record-and-score", action="store_true",
                        help="Record a play.py rollout of every candidate and score it "
                             "with the VLM (needs local docker + GPU; one VLM call per "
                             "candidate). Does not change selection or feedback.")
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
        if args.vlm:
            refine_cfg["vlm_feedback"] = True
        if args.record_and_score or args.vlm:
            refine_cfg["record_and_score_videos"] = True
        run_refinement(settings, task_cfg, refine_cfg, resume_dir=args.resume)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
