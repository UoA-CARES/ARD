"""
Train one candidate on this machine, with scripts/docker_train.py of the tasks repo.

That script does all the Docker work, and its exit code says how the training ended:
0 = complete, 1 = the reward function failed, any other number = a tech break, which
is a problem with the machine or the setup.
"""

import os
import sys
import shutil
import logging
import subprocess
from typing import List, Optional
from dataclasses import dataclass

from . import config

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    status: str                       # "succeeded" | "failed" | "timed_out" | "tech_break"
    error: Optional[str] = None


class LocalRunner:
    def __init__(self):
        if not shutil.which("docker"):
            raise RuntimeError("docker not found on PATH")

    def run(
        self, codebase: str, work_dir: str, train_args: List[str], timeout_seconds: int
    ) -> RunResult:
        """Train the code in ``codebase``, and save the logs in ``work_dir``.

        A tech break says nothing about the reward, so the training is started again.
        """
        tag = os.path.basename(work_dir)
        for attempt in range(1, config.MAX_TRAINING_ATTEMPTS + 1):
            logger.info(f"[{tag}] training, attempt {attempt} (log: {work_dir}/local_run.log)")
            result = self._run_once(codebase, work_dir, train_args, timeout_seconds)
            if result.status != "succeeded":
                logger.warning(f"[{tag}] {result.status}: {result.error}")
            if result.status != "tech_break":
                break
        return result

    def _run_once(
        self, codebase: str, work_dir: str, train_args: List[str], timeout_seconds: int
    ) -> RunResult:
        shutil.rmtree(work_dir, ignore_errors=True)
        os.makedirs(work_dir, exist_ok=True)
        log_path = os.path.join(work_dir, "local_run.log")
        script = os.path.join(codebase, "scripts", "docker_train.py")

        with open(log_path, "w") as log_fh:
            proc = subprocess.Popen(
                [sys.executable, script, *train_args],
                cwd=work_dir, stdout=log_fh, stderr=subprocess.STDOUT,
            )
            try:
                exit_code = proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                return RunResult("timed_out", f"exceeded timeout {timeout_seconds}s")
            finally:
                # After a timeout or Ctrl+C the script is still running. Stop it and
                # wait, because it has to remove its container.
                proc.terminate()
                proc.wait()

        if exit_code == 0:
            return RunResult("succeeded")
        with open(log_path, errors="replace") as log_fh:
            text = log_fh.read().strip()
        if exit_code == 1:
            # The error text for the LLM, normally about 5000 characters.
            start = max(text.rfind("Traceback (most recent call last)"), len(text) - 10000, 0)
            return RunResult("failed", text[start:])
        return RunResult("tech_break", text.rpartition("\n")[2])  # the status line
