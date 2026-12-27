"""
Train and score the reward candidates.

- RewardEvaluator:  trains the candidates
- WorkspaceManager: makes a copy of the tasks repo with the candidate's reward
- Runner:           trains that copy, on this machine (in Docker) or on the HPC
- ResultProcessor:  finds the logs and writes the summary for the LLM
- FitnessScorer:    reads the fitness and selects the best candidate
"""

from .evaluator import RewardEvaluator
from .scorer import FitnessScorer
from .result_processor import ResultProcessor
from . import config

__all__ = ["RewardEvaluator", "FitnessScorer", "ResultProcessor", "config"]
