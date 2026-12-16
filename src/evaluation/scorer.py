"""Read the fitness of trained candidates from TensorBoard, and select the best one."""

import os
import logging
from math import isfinite
from statistics import fmean, stdev
from typing import List, Optional, Tuple

from .result_processor import load_accumulator
from . import config

logger = logging.getLogger(__name__)


class FitnessScorer:
    def __init__(self, fitness_tag: str = config.FITNESS_METRIC):
        self.fitness_tag = fitness_tag

    def score(self, record) -> float:
        """Read fitness from ``record.tb_path``, store it on the record, return it."""
        fitness = self.read_fitness(record.tb_path) if record.tb_path else float("-inf")
        record.fitness = fitness
        return fitness

    def score_all(self, records: List) -> List:
        """Score every captured record in ``records``; returns the same list."""
        for record in records:
            self.score(record)
        return records

    def read_fitness(self, tb_file: Optional[str]) -> float:
        """Return the max value of the fitness metric over training (-inf if absent)."""
        if not tb_file or not os.path.exists(tb_file):
            logger.error(f"TensorBoard file not found: {tb_file}")
            return float("-inf")
        try:
            ea = load_accumulator(tb_file)
            tag = self._resolve_tag(ea, self.fitness_tag)
            if tag is None:
                logger.warning(
                    f"Fitness tag {self.fitness_tag!r} not found. "
                    f"Available: {ea.scalars.Keys()}"
                )
                return float("-inf")
            events = ea.Scalars(tag)
            if not events:
                return float("-inf")
            return float(max(e.value for e in events))
        except Exception as e:  # noqa: BLE001 - TB parsing surfaces many error types
            logger.error(f"Error reading fitness from {tb_file}: {e}")
            return float("-inf")

    def _resolve_tag(self, ea, wanted: str) -> Optional[str]:
        """Find the full tag, for example "Episode/fitness_function".

        The last part must match exactly. With ``endswith``, a reward component of the
        LLM ("Episode/components_fitness_function") could be taken for the score.
        """
        keys = ea.scalars.Keys()
        if wanted in keys:
            return wanted
        suffix = wanted.split("/")[-1]
        matches = [k for k in keys if k.split("/")[-1] == suffix]
        if matches:
            if len(matches) > 1:
                logger.warning(f"Multiple tags match {wanted!r}: {matches}; using {matches[0]}")
            return matches[0]
        return None

    @staticmethod
    def select_best(records: List):
        """Return the record with the highest fitness (None if no record has one).

        Also sets ``selected_best`` on that record, and clears it on the others.
        """
        scored = [r for r in records if isfinite(r.fitness)]
        for r in records:
            r.selected_best = False
        if not scored:
            logger.warning("No scored candidates to select from")
            return None
        best = max(scored, key=lambda r: r.fitness)
        best.selected_best = True
        logger.info(f"Best candidate: {best}")
        return best

    @staticmethod
    def summarise(records: List) -> Tuple[List[float], float, float]:
        """Return ``(values, mean, std)`` of the fitness over the eval seeds.

        Seeds without a fitness are left out, so ``len(values)`` is the number that worked.
        """
        values = [r.fitness for r in records if isfinite(r.fitness)]
        if not values:
            logger.warning("No scored records to summarise")
            return [], float("-inf"), 0.0
        return values, fmean(values), stdev(values) if len(values) > 1 else 0.0
