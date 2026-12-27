"""The LLM that writes the ``compute_reward`` methods, as in Eureka."""

import re
import os
import logging

from openai import OpenAI

from src.refinement.files_operation import load_prompts

logger = logging.getLogger(__name__)

COMPUTE_REWARD_RE = re.compile(r"def\s+compute_reward\s*\(\s*self\b", re.DOTALL)

# For a failed candidate without a known reason.
GENERIC_FAILURE_MSG = (
    "No reward function trained successfully this iteration, and the reason was not "
    "captured. Rewrite an entirely new reward function."
)

_CODE_PATTERNS = [
    r"```python(.*?)```",
    r"```(.*?)```",
]


class EurekaAgent:
    """
    Args:
        task_description: The goal of the task, in plain language.
        reward_template: The task's original ``compute_reward`` method.
        env_source: The task's full env file.
        agent_config: The ``agent`` block of configs/refineconfig.yaml.
        name_map: Which index is which part of the robot (``name_map`` in ard_meta.yaml).
    """

    def __init__(
        self,
        task_description: str,
        reward_template: str,
        env_source: str,
        agent_config: dict,
        name_map: str = None,
    ):
        self.name_map = name_map
        self.prompts = load_prompts()
        self.task_description = task_description
        self.reward_template = reward_template
        self.env_source = env_source

        self.model = agent_config.get("model")
        self.base_url = agent_config.get("base_url")
        self.samples = int(agent_config.get("sample", 4))
        self.temperature = float(agent_config.get("temperature", 0.8))
        self.top_p = float(agent_config.get("top_p", 1.0))

        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            logger.warning("OPENROUTER_API_KEY is not set; LLM calls will fail.")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

        self.code_output_tip = self.prompts["code_output_tip"]

        self.messages = self._init_messages()

    def _init_messages(self):
        system_content = (
            self.prompts["initial_system"].format(
                task_reward_template=self.reward_template
            )
            + self.code_output_tip
        )
        user_content = self.prompts["initial_user"].format(
            task_obs_code_string=self.env_source,
            name_map=f"Facts about the robot:\n\n{self.name_map.strip()}\n\n" if self.name_map else "",
            task_description=self.task_description,
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def receive_feedback(
        self,
        best_response_text: str,
        summary_path: str = None,
        failure_msg: str = None,
    ) -> str:
        """Add the result of an iteration to the messages. Returns the feedback text.

        Args:
            best_response_text: The LLM response of one candidate: the best one, or a
                failed one if all failed. The other arguments are about the same one.
            summary_path: Its training summary, if it was trained.
            failure_msg: Otherwise, the reason why it failed.
        """
        if summary_path and os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                summary = f.read()
            feedback_content = (
                self.prompts["policy_feedback"]
                + "\n"
                + summary
                + "\n"
                + self.prompts["code_feedback"]
            )
        else:
            feedback_content = self.prompts["execution_error_feedback"].format(
                traceback_msg=failure_msg or GENERIC_FAILURE_MSG
            )
        feedback_content += self.code_output_tip

        assistant_msg = {"role": "assistant", "content": best_response_text}
        user_msg = {"role": "user", "content": feedback_content}
        if len(self.messages) == 2:
            self.messages += [assistant_msg, user_msg]
        else:
            # Keep only the last answer and its feedback, as in Eureka.
            self.messages[-2] = assistant_msg
            self.messages[-1] = user_msg
        return feedback_content

    def func_gen(self, messages, seed=None):
        """Ask the LLM for a reward. Returns (compute_reward code, full response).

        Each candidate needs its own ``seed``. With the same prompt and the same seed,
        some providers always return the same answer.
        """
        max_retries = 10
        for attempt in range(1, max_retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    seed=seed,
                    n=1,
                    messages=messages,
                )
                response = completion.choices[0].message.content
                code = self._extract_method(response)
                if code is not None:
                    return code, response
                logger.warning(f"Attempt {attempt}: no valid compute_reward in response")
            except Exception as e:  # noqa: BLE001 - surface API/transport errors and retry
                logger.warning(f"Attempt {attempt} failed: {e}")
        raise RuntimeError(
            "Failed to generate a valid compute_reward method after 10 attempts."
        )

    @staticmethod
    def _extract_method(response: str):
        """Return the first code block with a compute_reward method."""
        for pattern in _CODE_PATTERNS:
            for match in re.findall(pattern, response, re.DOTALL):
                block = match.strip()
                if COMPUTE_REWARD_RE.search(block):
                    return block
        # Some responses are only the method, without a code block.
        if COMPUTE_REWARD_RE.search(response):
            return response.strip()
        return None
