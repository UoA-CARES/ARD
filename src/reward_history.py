"""
Everything about every reward candidate: its code, training, fitness and feedback.

The threads that call the LLM add their records at the same time, so RewardHistory
uses a lock.
"""

import os
import json
import time
import logging
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict
from math import isfinite

logger = logging.getLogger(__name__)

STATUS_PENDING = "pending"
STATUS_GENERATED = "generated"         # the LLM wrote a valid compute_reward
STATUS_GEN_FAILED = "gen_failed"       # the LLM wrote no valid compute_reward
STATUS_BUILD_FAILED = "build_failed"   # the reward can't be put into the env file
STATUS_NO_METRICS = "no_metrics"       # trained, but there are no TensorBoard logs
# The other values come from runner.RunResult, for example "succeeded".


@dataclass
class RewardRecord:
    """One reward candidate, which is one training."""

    iteration: int                       # starts at 1
    index: int                           # position in the iteration
    phase: str                           # "run" (search) | "eval" (final score)
    tag: str                             # unique name, e.g. "iter1_run_0"
    seed: Optional[int] = None           # training seed (None: the one of the task)

    # LLM
    model: Optional[str] = None
    temperature: Optional[float] = None
    gen_seed: Optional[int] = None
    raw_response: Optional[str] = None
    reward_method: Optional[str] = None  # the compute_reward code in raw_response
    gen_error: Optional[str] = None

    # training
    status: str = STATUS_PENDING
    eval_error: Optional[str] = None
    log_path: Optional[str] = None       # rl_games run folder
    tb_path: Optional[str] = None        # TensorBoard file
    summary_path: Optional[str] = None   # summary for the LLM
    checkpoint_path: Optional[str] = None

    # result
    fitness: float = field(default_factory=lambda: float("-inf"))
    selected_best: bool = False
    feedback_text: Optional[str] = None  # what the LLM was told about it

    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def has_method(self) -> bool:
        return bool(self.reward_method)

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded" and self.tb_path is not None

    def to_dict(self) -> Dict:
        """Return a dict for JSON, which has no -inf (a missing fitness becomes null)."""
        d = asdict(self)
        if not isfinite(self.fitness):
            d["fitness"] = None
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "RewardRecord":
        """The reverse of to_dict. Fields that no longer exist are ignored."""
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("fitness") is None:
            d["fitness"] = float("-inf")
        return cls(**d)

    def __repr__(self):
        fit = f"{self.fitness:.4f}" if isfinite(self.fitness) else "n/a"
        return (f"RewardRecord(tag={self.tag}, status={self.status}, "
                f"fitness={fit}, best={self.selected_best})")


class RewardHistory:
    """All records of a run, saved as ``<output_dir>/reward_history.json``."""

    def __init__(self, output_dir: Optional[str] = None):
        self._lock = threading.Lock()
        self._records: List[RewardRecord] = []
        self.output_dir = output_dir

    def new_record(self, **fields) -> RewardRecord:
        """Create a record and add it to the history."""
        record = RewardRecord(**fields)
        with self._lock:
            self._records.append(record)
        return record

    def update(self, record: RewardRecord, **fields) -> RewardRecord:
        """Set fields of a record, and its ``updated_at``."""
        with self._lock:
            for key, value in fields.items():
                setattr(record, key, value)
            record.updated_at = time.time()
        return record

    def all(self) -> List[RewardRecord]:
        with self._lock:
            return list(self._records)

    def for_iteration(
        self, iteration: int, phase: Optional[str] = None
    ) -> List[RewardRecord]:
        """The records of one iteration (and one phase), sorted by index."""
        with self._lock:
            records = [
                r for r in self._records
                if r.iteration == iteration and (phase is None or r.phase == phase)
            ]
        return sorted(records, key=lambda r: r.index)

    def save_json(self, path: Optional[str] = None) -> Optional[str]:
        """Save all records. Returns the path."""
        if path is None:
            if not self.output_dir:
                return None
            path = os.path.join(self.output_dir, "reward_history.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Write, then rename: a crash must not leave half a file, because --resume needs it.
        tmp_path = path + ".tmp"
        with self._lock:  # also for the file, because HPC trainings can end at the same time
            payload = [r.to_dict() for r in self._records]
            with open(tmp_path, "w") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_path, path)
        logger.info(f"Reward history written to {path} ({len(payload)} records)")
        return path

    def load_json(self, path: Optional[str] = None) -> int:
        """Load the saved records. Returns how many there are."""
        if path is None:
            path = os.path.join(self.output_dir, "reward_history.json")
        with open(path) as fh:
            payload = json.load(fh)
        records = [RewardRecord.from_dict(d) for d in payload]
        with self._lock:
            self._records = records
        return len(records)
