"""
VLM Evaluation Module for Critiquing Videos and Images
This module provides functionality to evaluate videos and images using a Visual Language Model (VLM).
Returns natural language feedback and a visual score based on the the input video or images.
Visual score is used with fitness to select the best reward candidate, of which the VLM feedback is then appended onto the candidate's reward reflection
for the next iteration of candidates. 

Recording is currently only support on local. `play.py` jobs cannot be submitted to the CARES HPC Scheduler at this moment.
Instead, ARD with the `--record-and-score` flag will automatically deploy a container on the local machine to record videos of trained policies
coming back from the HPC. 

Main classes:
- VLM: Top level. Processes video/images and settings.
- VLMFeedbackAgent: Generates natural language feedback based on the video/images and task description.
"""

from .vlm_system import VLM
from .vlm_agent import VLMFeedbackAgent

__all__ = [
    "VLM",
    "VLMFeedbackAgent",
]

__version__ = "0.2.0"
