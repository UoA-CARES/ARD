"""
Train the candidates one by one, and write the results on their records.
The fitness is read later, by the FitnessScorer.
"""

import os
import shlex
import logging
from typing import Dict, List, Optional

from .local_runner import LocalRunner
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
        runner: The ``runner`` block of configs/settings.yaml.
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
            build_root=build_root,
        )
        self.runner = LocalRunner()
        self.processor = ResultProcessor()
        # main.py puts a function(record) here, which saves the progress for --resume.
        self.on_record_done = None

    def get_reward_template(self) -> str:
        return self.workspace.get_reward_template()

    def get_env_source(self) -> str:
        return self.workspace.get_env_source()

    @staticmethod
    def _checkpoint_epoch(checkpoint_path: str) -> int:
        """Return the number of epochs that a checkpoint was trained for (0 if unknown)."""
        try:
            import torch
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            return int(state.get("epoch", 0))
        except Exception as e:  # noqa: BLE001 - any read/unpickle failure
            logger.warning(f"Could not read epoch count from {checkpoint_path}: {e}")
            return 0

    def _build_train_args(
        self, seed: Optional[int], checkpoint_path: Optional[str]
    ) -> List[str]:
        """Arguments for the training script, see the README of ard-isaaclab-tasks."""
        args = ["--task", self.task, "--headless"]
        if seed is not None:
            args += ["--seed", str(seed)]
        max_iterations = self.max_iterations
        if checkpoint_path:
            args += ["--checkpoint", checkpoint_path]
            # rl_games continues to count from the epoch of the checkpoint, so add it.
            if max_iterations is not None:
                max_iterations = int(max_iterations) + self._checkpoint_epoch(checkpoint_path)
        if max_iterations is not None:
            args += ["--max_iterations", str(max_iterations)]
        if self.num_envs is not None:
            args += ["--num_envs", str(self.num_envs)]
        if "Vision" in self.task:
            args.append("--enable_cameras")  # train.py does not do it by itself
        return args + self.extra_args

    def evaluate(
        self,
        records: List[RewardRecord],
        checkpoint_path: Optional[str] = None,
    ) -> List[RewardRecord]:
        """Train all records. With ``checkpoint_path`` (warm start), they continue from it."""
        for record in records:
            if self._is_done(record):
                logger.info(f"[{record.tag}] already finished; skipping (resume)")
                continue
            try:
                self._run_record(record, checkpoint_path)
            finally:
                if self.on_record_done is not None:
                    self.on_record_done(record)

        return records

    def _run_record(self, record: RewardRecord, checkpoint_path: Optional[str]):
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
            train_args=self._build_train_args(record.seed, checkpoint_path),
            timeout_seconds=self.timeout_seconds,
        )
        record.status = result.status
        if result.status != "succeeded":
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

    @staticmethod
    def _is_done(record: RewardRecord) -> bool:
        """True if this candidate was trained before a --resume, and its results exist."""
        return (
            record.status == "succeeded"
            and record.tb_path is not None
            and os.path.exists(record.tb_path)
        )
