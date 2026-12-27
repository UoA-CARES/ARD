"""
Train the candidates, and write the results on their records.
The fitness is read later, by the FitnessScorer.
"""

import os
import shlex
import signal
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from .runner import Runner
from .workspace_manager import WorkspaceManager
from .reward_injection import RewardInjectionError
from .result_processor import ResultProcessor
from . import config
from src.reward_history import (
    RewardRecord,
    STATUS_GEN_FAILED,
    STATUS_BUILD_FAILED,
    STATUS_NO_METRICS,
)

logger = logging.getLogger(__name__)


class RewardEvaluator:
    """
    Args:
        tasks_repo: Path to the ard-isaaclab-tasks checkout.
        env_file_rel: The task's env file, relative to ``tasks_repo``.
        task: Registered task ID, e.g. ``Isaac-ARD-Cartpole-v0``.
        runner: The ``runner`` block of configs/refineconfig.yaml.
        output_dir: Each candidate trains and saves its logs in ``<output_dir>/<tag>/``.
        build_root: Folder for the code of the candidates (default: a temp dir).
    """

    def __init__(
        self,
        tasks_repo: str,
        env_file_rel: str,
        task: str,
        runner: Dict,
        output_dir: str,
        build_root: Optional[str] = None,
    ):
        self.task = task
        self.output_dir = os.path.abspath(os.path.expanduser(output_dir))
        os.makedirs(self.output_dir, exist_ok=True)

        self.timeout_seconds = int(
            runner.get("timeout_seconds", config.DEFAULT_TRAINING_TIMEOUT)
        )
        self.max_iterations = runner.get("max_iterations")
        self.num_envs = runner.get("num_envs")
        self.extra_args = shlex.split(runner.get("extra_args") or "")

        self.workspace = WorkspaceManager(
            tasks_repo=tasks_repo,
            env_file_rel=env_file_rel,
            # each run has its own folder, because two runs can train at the same time
            build_root=build_root and os.path.join(
                build_root, task, os.path.basename(self.output_dir)
            ),
        )
        backend = runner.get("backend", "local")
        if backend not in ("local", "hpc"):
            raise ValueError(f"runner.backend must be local or hpc, not {backend}")
        hpc = backend == "hpc"
        self.runner = Runner(self.workspace.tasks_repo, hpc)
        # Trainings at the same time. On this machine only one, because they would share the GPU.
        self.parallel = int(runner.get("hpc_jobs", config.DEFAULT_HPC_JOBS)) if hpc else 1
        self.processor = ResultProcessor()
        # main.py puts a function(record) here, which saves the progress for --resume.
        self.on_record_done = None

    def get_reward_template(self) -> str:
        return self.workspace.get_reward_template()

    def get_env_source(self) -> str:
        return self.workspace.get_env_source()

    def _build_train_args(self, seed: Optional[int]) -> List[str]:
        """Arguments for the training script, see the README of ard-isaaclab-tasks."""
        args = ["--task", self.task, "--headless"]
        if seed is not None:
            args += ["--seed", str(seed)]
        if self.max_iterations is not None:
            args += ["--max_iterations", str(self.max_iterations)]
        if self.num_envs is not None:
            args += ["--num_envs", str(self.num_envs)]
        if "Vision" in self.task:
            args.append("--enable_cameras")  # train.py does not do it by itself
        return args + self.extra_args

    def evaluate(self, records: List[RewardRecord]) -> List[RewardRecord]:
        """Train all records: one at a time, or on the HPC up to ``hpc_jobs`` at a time."""
        executor = ThreadPoolExecutor(self.parallel)
        try:
            for future in as_completed([executor.submit(self._evaluate_record, r) for r in records]):
                future.result()
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not stop the clean-up
            logger.warning("Ctrl+C: stopping all trainings, please wait")
            self.runner.stop(cancel_jobs=True)
            raise
        except Exception:  # an error in one of the trainings
            self.runner.stop(cancel_jobs=False)
            raise
        finally:
            executor.shutdown(cancel_futures=True)
        return records

    def _evaluate_record(self, record: RewardRecord):
        if self._is_done(record):
            logger.info(f"[{record.tag}] already finished; skipping (resume)")
            return
        try:
            self._run_record(record)
        finally:
            if self.on_record_done is not None:
                self.on_record_done(record)

    def _run_record(self, record: RewardRecord):
        if not record.has_method:
            record.status = STATUS_GEN_FAILED
            return
        tag = record.tag
        try:
            codebase = self.workspace.build_codebase(record.reward_method, tag)
        except RewardInjectionError as e:
            logger.error(f"[{tag}] reward injection failed: {e}")
            record.status = STATUS_BUILD_FAILED
            record.eval_error = f"injection: {e}"
            return

        work_dir = os.path.join(self.output_dir, tag)
        result = self.runner.run(
            codebase=codebase,
            work_dir=work_dir,
            train_args=self._build_train_args(record.seed),
            timeout_seconds=self.timeout_seconds,
        )
        if result.status != "succeeded":
            record.status = result.status
            record.eval_error = result.error or result.status
            return

        captured = self.processor.capture(work_dir)
        if captured is None:
            record.status = STATUS_NO_METRICS
            record.eval_error = "no usable TensorBoard logs"
            return
        record.log_path = captured.log_path
        record.tb_path = captured.tb_path
        record.summary_path = captured.summary_path
        record.checkpoint_path = captured.checkpoint_path
        record.status = result.status  # last: "succeeded" means that the results are saved

    @staticmethod
    def _is_done(record: RewardRecord) -> bool:
        """True if the training ended with exit code 0 or 1. A tech break is trained again."""
        return record.status in ("succeeded", "failed")
