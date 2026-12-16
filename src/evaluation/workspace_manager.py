"""
Make a copy of the tasks repo for each candidate, with its reward in the env file.
The tasks repo itself is never changed.
"""

import os
import shutil
import logging
import tempfile
from typing import Optional

from .reward_injection import inject_reward, extract_method_source

logger = logging.getLogger(__name__)

# Not needed for a training, so not copied.
_EXCLUDE = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
            "logs", "outputs", "wandb"}


class WorkspaceManager:
    """
    Args:
        tasks_repo: Path to the ard-isaaclab-tasks checkout.
        env_file_rel: The task's env file, relative to ``tasks_repo``.
        build_root: Folder for the copies (default: a temp dir).
    """

    def __init__(
        self,
        tasks_repo: str,
        env_file_rel: str,
        build_root: Optional[str] = None,
    ):
        self.tasks_repo = os.path.abspath(os.path.expanduser(tasks_repo))
        self.env_file_rel = env_file_rel
        self.build_root = (
            os.path.abspath(os.path.expanduser(build_root))
            if build_root else tempfile.mkdtemp(prefix="ard_codebase_")
        )

        if not os.path.isdir(self.tasks_repo):
            raise ValueError(f"tasks_repo not found: {self.tasks_repo}")
        env_abs = os.path.join(self.tasks_repo, env_file_rel)
        if not os.path.isfile(env_abs):
            raise ValueError(f"Task env file not found: {env_abs}")
        os.makedirs(self.build_root, exist_ok=True)

    def get_reward_template(self) -> str:
        """Return the task's original ``compute_reward`` method, for the LLM prompt."""
        with open(os.path.join(self.tasks_repo, self.env_file_rel)) as fh:
            return extract_method_source(fh.read())

    def get_env_source(self) -> str:
        """Return the task's full env file, for the LLM prompt."""
        with open(os.path.join(self.tasks_repo, self.env_file_rel)) as fh:
            return fh.read()

    def build_codebase(self, reward_method_src: str, tag: str) -> str:
        """Copy the tasks repo, put the reward in, and return the path of the copy."""
        stage = os.path.join(self.build_root, f"stage_{tag}")
        if os.path.exists(stage):
            shutil.rmtree(stage)
        logger.info(f"Staging codebase for {tag} -> {stage}")
        shutil.copytree(
            self.tasks_repo,
            stage,
            ignore=shutil.ignore_patterns(*_EXCLUDE),
        )

        env_abs = os.path.join(stage, self.env_file_rel)
        with open(env_abs) as fh:
            original = fh.read()
        injected = inject_reward(original, reward_method_src)
        with open(env_abs, "w") as fh:
            fh.write(injected)
        return stage
