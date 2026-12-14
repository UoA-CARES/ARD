"""
Fitness judgement for evaluated reward candidates.

This is the "judge" half that was split out of the evaluator: given records the
evaluator has already trained and captured, it reads the fixed ``fitness_function``
metric from each one's TensorBoard log, writes it onto the record, and selects
the batch winner. The evaluator stays responsible only for dispatch + capture;
all metric reading and ranking lives here so the scoring policy can change
(e.g. mean-over-seeds, multi-objective) without touching dispatch.
"""

import os
import logging
from math import isfinite
from statistics import fmean, stdev
from typing import List, Optional, Tuple

from .result_processor import load_accumulator
from . import config

logger = logging.getLogger(__name__)


class FitnessScorer:
    """Reads the fitness metric from captured runs and ranks candidates."""

    def __init__(self, fitness_tag: str = config.FITNESS_METRIC):
        # Matched on the final path segment so whatever scope rl_games/
        # IsaacAlgoObserver prefixes it with (e.g. "Episode/fitness_function")
        # still resolves. See `_resolve_tag` for why it is not looser than that.
        self.fitness_tag = fitness_tag

    # ---------------------------------------------------------------- scoring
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
        """Resolve ``wanted`` to an actual scalar tag, by full tag or final segment.

        The match is deliberately anchored to a whole path segment
        ("Episode/fitness_function" resolves, "Episode/components_fitness_function" does
        not). A looser ``endswith`` would let an LLM-named reward component shadow
        the very metric the reward is scored on — the task layer already prefixes
        components with ``components_``, and this is the other half of that guarantee.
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

    # ---------------------------------------------------------------- ranking
    @staticmethod
    def select_best(records: List):
        """
        Mark and return the highest-fitness record in ``records``.

        Considers only records with a finite fitness (i.e. successfully trained
        and scored). Returns None if none qualify. Sets ``selected_best`` on the
        winner and clears it on the rest of the batch.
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
    def select_best_vlm(records: List, margin: float):
        """Select the best candidate based on a combination of VLM score and fitness score, with a margin for the fitness
        
        1. Gate candidates based on spread of fitness score: only consider candidates whose fitness is within (1-margin) of the fitness spread.
        2. Among the gated candidates, select the one with the highest VLM score.
        3. If there are multiple candidates with the same highest VLM score, select the one with the highest fitness score among them.
        4. Return the selected candidate.
        """

        # Get a list of all scored records
        scored = [r for r in records if isfinite(r.fitness)]
        # Clear the selected_best flag for all records and set it for the best candidate
        for r in records:
            r.selected_best = False

        if not scored:
            logger.warning("No candidates have a VLM score")
            return None

        # Calculate the spread amongst candidates
        best_fitness = max(r.fitness for r in scored)
        spread = best_fitness - min(f.fitness for f in scored)
        if spread == 0:
            threshold = best_fitness  # If all candidates have the same fitness, set threshold to best fitness
        else:
            threshold = best_fitness - margin * spread

        # Filter out records that do not meet the gate for the fitness. Filter out records that do not have a VLM score.
        gated = []
        for record in scored:
            if record.vlm_score is None:
                logger.warning(f"Candidate {record} does not have a VLM score and will be ignored in selection.")
                continue
            if record.fitness >= threshold:
                gated.append(record)


        if not gated:
            logger.warning("No candidates meet the fitness gate")
            return None

        best = max(gated, key=lambda r: (r.vlm_score, r.fitness))
        best.selected_best = True
        logger.info(f"Best candidate based on VLM and fitness: {best}")
        return best 

    @staticmethod
    def summarise(records: List) -> Tuple[List[float], float, float]:
        """
        Return ``(values, mean, std)`` over ``records`` — one reward's eval seeds.

        The mean is the score to report: a max over seeds would give the best
        moment of the luckiest seed (each seed's fitness is already a max over
        training events) and discard the variance the seeds were trained to
        measure. Unscored records are left out rather than counted as -inf, so
        ``len(values)`` says how many seeds actually ran. ``std`` is the sample
        std (0.0 for a single seed).
        """
        values = [r.fitness for r in records if isfinite(r.fitness)]
        if not values:
            logger.warning("No scored records to summarise")
            return [], float("-inf"), 0.0
        return values, fmean(values), stdev(values) if len(values) > 1 else 0.0
