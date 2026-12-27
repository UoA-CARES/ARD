"""Constants for the evaluation package."""

from tensorboard.backend.event_processing import event_accumulator as _ea

# The only method that ARD rewrites in a task's env file.
REWARD_METHOD_NAME = "compute_reward"

# The fixed score of a task. Every task logs it as Episode/fitness_function.
FITNESS_METRIC = "fitness_function"

# The tasks log each reward component as Episode/components_<name>, and the total
# reward as Episode/components_total.
REWARD_SCALAR_PREFIX = "components_"
REWARD_TOTAL_METRIC = REWARD_SCALAR_PREFIX + "total"

# The scalars that the LLM sees after a training: everything that the task logs
# (Episode/...), and these few from rl_games.
SUMMARY_TAG_SCOPE = "Episode/"
SUMMARY_TAG_ALLOWLIST = (
    "episode_lengths/iter",
    "rewards/iter",
    "losses/entropy",
    "info/last_lr",
)

# Default time limit of one training, in seconds.
DEFAULT_TRAINING_TIMEOUT = 36000

# How often a training is started in total, if it ends with a tech break each time.
MAX_TRAINING_ATTEMPTS = 3

# Default number of HPC jobs at the same time.
DEFAULT_HPC_JOBS = 16

# Seconds to wait after a problem with the HPC, the NAS or the network, before the next attempt.
HPC_RETRY_PAUSE = 300

# 0 = load all entries of a TensorBoard file.
TENSORBOARD_SIZE_GUIDANCE = {
    _ea.COMPRESSED_HISTOGRAMS: 0,
    _ea.IMAGES: 0,
    _ea.AUDIO: 0,
    _ea.SCALARS: 0,
    _ea.HISTOGRAMS: 0,
}

# The summary for the LLM is saved as <run>/training_record/training_summary.txt.
TRAINING_RECORD_DIR = "training_record"
TRAINING_SUMMARY_FILE = "training_summary.txt"
