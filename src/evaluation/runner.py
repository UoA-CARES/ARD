"""
Train one candidate with a script of the tasks repo: scripts/docker_train.py on this
machine, or scripts/hpc_train.py on the CARES HPC.

Both scripts have the same arguments, and the exit code says how the training ended:
0 = complete, 1 = the reward function failed, any other number = a tech break, which
is a problem with the machine or the setup.
"""

import os
import re
import sys
import time
import shutil
import logging
import threading
import subprocess
from typing import List, Optional
from dataclasses import dataclass

from . import config

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    status: str                       # "succeeded" | "failed" | "timed_out" | "tech_break"
                                      # (and "hpc_problem", but only inside of Runner)
    error: Optional[str] = None


class Runner:
    def __init__(self, tasks_repo: str, hpc: bool):
        self.hpc = hpc
        self.stopping = threading.Event()  # set by stop()
        self.cancel_jobs = False
        if not shutil.which("docker"):
            raise RuntimeError("docker not found on PATH")
        if hpc:
            # Log in and mount the NAS (the network disk of the HPC) once at the start,
            # because a new mount asks for the password of this computer.
            check = "import hpc_train; hpc_train.connect(); hpc_train.mount_nas()"
            scripts = os.path.join(tasks_repo, "scripts")
            if subprocess.run([sys.executable, "-c", check], cwd=scripts).returncode != 0:
                raise RuntimeError("the HPC is not ready, see the reason above")

    def stop(self, cancel_jobs: bool):
        """Stop all trainings. The HPC jobs are cancelled, or they continue for a --resume."""
        self.cancel_jobs = cancel_jobs
        self.stopping.set()

    def run(
        self, codebase: str, work_dir: str, train_args: List[str], timeout_seconds: int
    ) -> RunResult:
        """Train the code in ``codebase``, and save the logs in ``work_dir``.

        A tech break says nothing about the reward, so the training is started again.
        """
        tag = os.path.basename(work_dir)
        for attempt in range(1, config.MAX_TRAINING_ATTEMPTS + 1):
            if self.stopping.is_set():
                self._stop_training(work_dir)
            logger.info(f"[{tag}] training, attempt {attempt} (log: {work_dir}/run.log)")
            result = self._run_once(codebase, work_dir, train_args, timeout_seconds)
            if result.status != "succeeded":
                logger.warning(f"[{tag}] {result.status}: {result.error}")
            if result.status == "hpc_problem":
                if attempt == config.MAX_TRAINING_ATTEMPTS:
                    # Stop ARD, because the next trainings would have the same problem.
                    raise RuntimeError(f"[{tag}] the HPC does not work: {result.error}")
                self.stopping.wait(config.HPC_RETRY_PAUSE)
            elif result.status != "tech_break":
                break
        return result

    def _run_once(
        self, codebase: str, work_dir: str, train_args: List[str], timeout_seconds: int
    ) -> RunResult:
        log_path = os.path.join(work_dir, "run.log")
        script = os.path.join(codebase, "scripts", "hpc_train.py" if self.hpc else "docker_train.py")
        end = time.monotonic() + timeout_seconds

        old_job, state, has_results = self._read_job(work_dir)
        if state in ("open", "completed") and not has_results:
            # A job of the last attempt, or from before a --resume. Do not submit a second one.
            logger.info(f"[{os.path.basename(work_dir)}] waiting for its HPC job {old_job}")
            train_args = ["--job_id", old_job]
        else:
            old_job = None
            shutil.rmtree(work_dir, ignore_errors=True)
            os.makedirs(work_dir, exist_ok=True)
        if self.hpc:  # the HPC has its own time limit, because the time in the queue does not count
            train_args = [*train_args, "--max_runtime_hours", str(timeout_seconds / 3600)]
            end = float("inf")

        with open(log_path, "a") as log_fh:  # "a", because the id of the old job must stay in it
            # Ctrl+C must reach only ARD. If it ended hpc_train.py while that submits a job,
            # nobody would know the job id. So the script has its own session. It still gets a
            # SIGTERM when ARD is killed (`kill`, the stop button of VS Code), because
            # otherwise the training would stay on the GPU.
            proc = subprocess.Popen(
                ["setpriv", "--pdeathsig", "TERM", sys.executable, script, *train_args],
                cwd=work_dir, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True,
            )
            while proc.poll() is None and time.monotonic() < end:
                time.sleep(1)
                # An HPC job can only be cancelled when its id is in the log.
                if self.stopping.is_set() and (not self.hpc or self._read_job(work_dir)[1] == "open"):
                    break
            exit_code = proc.poll()
            # After a timeout or Ctrl+C the script is still running. Stop it and
            # wait, because it has to remove its container.
            proc.terminate()
            proc.wait()

        if self.stopping.is_set() and exit_code not in (0, 1):
            self._stop_training(work_dir)
        if exit_code is None:
            return RunResult("timed_out", f"exceeded timeout {timeout_seconds}s")
        if exit_code == 0:
            return RunResult("succeeded")
        job_id, state, has_results = self._read_job(work_dir)
        if job_id and exit_code == 1:  # hpc_train.py saves the printed text of the training here
            log_path = os.path.join(work_dir, "logs", "hpc", f"{job_id}.log")
        with open(log_path, errors="replace") as log_fh:
            text = log_fh.read().strip()
        if exit_code == 1:
            # The error text for the LLM, normally about 5000 characters.
            start = max(text.rfind("Traceback (most recent call last)"), len(text) - 10000, 0)
            return RunResult("failed", text[start:])
        error = text.rpartition("\n")[2]  # the status line
        if state == "timeout":
            return RunResult("timed_out", f"exceeded timeout {timeout_seconds}s")
        if "the HPC login failed" in error:  # not again: many failed logins can lock the account
            raise RuntimeError(error)
        if state == "cancelled":
            error = f"the HPC job {job_id} was cancelled"
            if not old_job:  # not by the last Ctrl+C, so do not submit it again
                raise RuntimeError(error)
        elif self.hpc and not has_results:
            return RunResult("hpc_problem", error)
        return RunResult("tech_break", error)

    def _read_job(self, work_dir: str):
        """Read in run.log what hpc_train.py has printed about its HPC job.

        Returns (job id, state, True if its results are in ``work_dir``). The state is "open"
        until the job has ended.
        """
        log_path = os.path.join(work_dir, "run.log")
        if not self.hpc or not os.path.exists(log_path):
            return None, None, False
        with open(log_path, errors="replace") as log_fh:
            text = log_fh.read()
        last_start = re.search(r".*\[hpc_train\] job (\S+), it continues(.*)", text, re.DOTALL)
        if not last_start:
            return None, None, False
        job_id, text = last_start.groups()
        ended = re.search(r"\[hpc_train\] \d\d:\d\d (completed|failed|cancelled|timeout)\b", text)
        return job_id, ended[1] if ended else "open", "[hpc_train] the results are in" in text

    def _stop_training(self, work_dir: str):
        """End this training, because ARD stops."""
        tag = os.path.basename(work_dir)
        job_id, state, _ = self._read_job(work_dir)
        if state == "open" and not self.cancel_jobs:
            logger.warning(f"[{tag}] its HPC job {job_id} continues, --resume waits for it")
        elif state == "open":
            try:
                from hpc_client import HPCClient  # here, because only the HPC needs it

                HPCClient.from_config().cancel(job_id)  # with the login of hpc_train.py
                logger.warning(f"[{tag}] cancelled its HPC job {job_id}")
            except Exception as error:
                logger.error(f"[{tag}] please run: hpc-client cancel {job_id} ({error!r})")
        raise RuntimeError("ARD stops")
