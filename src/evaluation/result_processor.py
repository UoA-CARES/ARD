"""
Find the logs of a training, and write the summary that the LLM gets as feedback.

rl_games saves them in ``logs/rl_games/<config>/<run>/``: the TensorBoard file in
``summaries/`` and the checkpoints in ``nn/``.
"""

import os
import glob
import logging
from typing import Optional
from dataclasses import dataclass

import numpy as np
from tensorboard.backend.event_processing import event_accumulator

from . import config

logger = logging.getLogger(__name__)


def load_accumulator(tb_file: str):
    """Load a TensorBoard file."""
    ea = event_accumulator.EventAccumulator(
        tb_file, size_guidance=config.TENSORBOARD_SIZE_GUIDANCE
    )
    ea.Reload()
    return ea


@dataclass
class CapturedArtifacts:
    log_path: str            # rl_games run folder
    tb_path: str             # TensorBoard file
    summary_path: str        # summary for the LLM
    checkpoint_path: Optional[str] = None  # trained policy


class ResultProcessor:
    @staticmethod
    def find_event_file(root: str) -> Optional[str]:
        """Find the TensorBoard file: first in a summaries/ folder, then the largest one."""
        candidates = glob.glob(
            os.path.join(root, "**", "events.out.tfevents.*"), recursive=True
        )
        if not candidates:
            return None
        candidates.sort(
            key=lambda p: ("summaries" in p.split(os.sep), os.path.getsize(p)),
            reverse=True,
        )
        return candidates[0]

    @staticmethod
    def find_checkpoint(run_dir: str) -> Optional[str]:
        """Find the trained policy.

        rl_games keeps the best policy in ``<name>.pth``. If a short training does not have
        it yet, take the newest ``last_<name>_ep_<N>_rew_<R>.pth``.
        """
        candidates = glob.glob(os.path.join(run_dir, "nn", "*.pth"))
        if not candidates:
            return None
        best = [c for c in candidates if not os.path.basename(c).startswith("last_")]
        if best:
            return max(best, key=os.path.getmtime)
        return max(candidates, key=os.path.getmtime)

    def capture(self, work_dir: str) -> Optional[CapturedArtifacts]:
        """Find the logs in ``work_dir`` and write the summary. None if there are no logs."""
        tb_path = self.find_event_file(work_dir)
        if not tb_path:
            logger.error(f"No TensorBoard event file under {work_dir}")
            return None

        run_dir = os.path.dirname(os.path.dirname(tb_path)) \
            if os.path.basename(os.path.dirname(tb_path)) == "summaries" \
            else os.path.dirname(tb_path)

        record_dir = os.path.join(run_dir, config.TRAINING_RECORD_DIR)
        os.makedirs(record_dir, exist_ok=True)
        summary_path = os.path.join(record_dir, config.TRAINING_SUMMARY_FILE)
        self.summarise_tensorboard(tb_path, summary_path)

        captured = CapturedArtifacts(
            log_path=run_dir, tb_path=tb_path, summary_path=summary_path,
            checkpoint_path=self.find_checkpoint(run_dir),
        )
        logger.info(f"Captured artifacts: {run_dir}")
        return captured

    @staticmethod
    def group_tags(scalar_tags):
        """Split the tags for the LLM into (reward, evaluation, training).

        The other tags of rl_games are left out, see ``config.SUMMARY_TAG_ALLOWLIST``.
        """
        reward, evaluation, training = [], [], []
        for tag in scalar_tags:
            in_scope = tag.startswith(config.SUMMARY_TAG_SCOPE)
            if not in_scope and tag not in config.SUMMARY_TAG_ALLOWLIST:
                continue
            leaf = tag.split("/")[-1]
            if in_scope and leaf.startswith(config.REWARD_SCALAR_PREFIX):
                reward.append(tag)
            elif in_scope and leaf in (config.FITNESS_METRIC, "consecutive_successes"):
                evaluation.append(tag)
            else:
                training.append(tag)
        # The total comes first, because the LLM compares the components with it.
        reward.sort(key=lambda t: (t.split("/")[-1] != config.REWARD_TOTAL_METRIC, t))
        order = {t: i for i, t in enumerate(config.SUMMARY_TAG_ALLOWLIST)}
        training.sort(key=lambda t: (order.get(t, len(order)), t))
        return reward, evaluation, training

    def summarise_tensorboard(self, event_file_path: str, output_txt_path: str):
        """Write the summary for the LLM."""
        try:
            acc = load_accumulator(event_file_path)
            reward, evaluation, training = self.group_tags(acc.Tags()["scalars"])

            lines = [
                "## Reinforcement Learning Model Performance Summary\n",
                f"Source File: {os.path.basename(event_file_path)}\n",
                "-" * 40 + "\n",
            ]
            sections = (
                ("Reward components (from your `compute_reward`)", reward),
                ("Task evaluation metric (fixed — you cannot change it)", evaluation),
                ("Training diagnostics", training),
            )
            for heading, tags in sections:
                if not tags:
                    continue
                lines.append(f"# {heading}\n")
                for tag in tags:
                    lines.extend(self._summarise_tag(acc, tag))

            if not reward:
                lines.append(
                    "NOTE: no `components_*` scalars were logged, so no reward component "
                    "could be reported. Make sure `compute_reward` returns its "
                    "components dict.\n"
                )

            with open(output_txt_path, "w") as f:
                f.write("\n".join(lines))
            logger.info(f"Summary written to {output_txt_path}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error summarizing TensorBoard file: {e}")

    def _summarise_tag(self, acc, tag: str) -> list:
        """Return the statistics and the trend of one scalar, as lines of text."""
        values = np.array([e.value for e in acc.Scalars(tag)])
        if len(values) == 0:
            return []

        initial_idx = max(int(len(values) * 0.1), 1)
        mid_idx = int(len(values) * 0.5)
        initial_perf = np.mean(values[:initial_idx])
        mid_perf = values[mid_idx]
        final_perf = np.mean(values[-initial_idx:])

        return [
            f"## Metric: {tag}\n",
            "- **Overall Statistics:**",
            f"  - Mean: {np.mean(values):.4f}",
            f"  - Std Dev: {np.std(values):.4f} (Measures stability/variance)",
            f"  - Max Value: {np.max(values):.4f}",
            f"  - Min Value: {np.min(values):.4f}\n",
            "- **Performance Trend:**",
            f"  - Initial Performance (first 10%): ~{initial_perf:.4f}",
            f"  - Mid-Training Performance (at 50%): ~{mid_perf:.4f}",
            f"  - Final Performance (last 10%): ~{final_perf:.4f}\n",
            "-" * 40 + "\n",
        ]
