"""
Replace the ``compute_reward`` method in a task's env file with the one of the LLM.

Nothing else in the file changes. So the LLM can't change the logging of the reward
components (in ``_get_rewards``) or the ``fitness_function`` score (in ``_get_dones``).
"""

import ast
import re
import textwrap
from typing import Optional

from . import config

REWARD_METHOD = config.REWARD_METHOD_NAME
# These methods of the tasks compute fitness_function.
SCORE_METHODS = ("_get_dones", "_update_success_metrics", "_log_fitness")


class RewardInjectionError(ValueError):
    """The env file or the proposed reward can't be used."""


def _find_reward_method(module: ast.Module) -> Optional[ast.FunctionDef]:
    """Return the ``compute_reward`` method of the first class that has one."""
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == REWARD_METHOD:
                    return item
    return None


def extract_method_source(env_source: str) -> str:
    """Return the source text of ``compute_reward``, with its comments."""
    method = _find_reward_method(ast.parse(env_source))
    if method is None:
        raise RewardInjectionError(
            f"Could not find method {REWARD_METHOD!r} in the env source"
        )
    lines = env_source.splitlines()
    # Include any decorators in the slice.
    start = min([method.lineno] + [d.lineno for d in method.decorator_list]) - 1
    end = method.end_lineno
    return "\n".join(lines[start:end])


def _parse_reward_method(designed_src: str) -> ast.FunctionDef:
    """Check the reward of the LLM and return its function."""
    designed_src = textwrap.dedent(designed_src).strip()
    try:
        snippet = ast.parse(designed_src)
    except SyntaxError as e:
        raise RewardInjectionError(f"Proposed reward is not valid Python: {e}") from e

    func = next(
        (n for n in snippet.body if isinstance(n, ast.FunctionDef)), None
    )
    if func is None:
        raise RewardInjectionError(
            "Proposed reward contains no function definition"
        )

    if not func.args.args or func.args.args[0].arg != "self":
        raise RewardInjectionError(
            "Proposed reward method must take 'self' as its first parameter"
        )
    func.name = REWARD_METHOD
    func.decorator_list = []
    _check_returns_pair(func)
    _check_only_reads(func)
    return func


def _runs_once(node: ast.If) -> list:
    """The writes of ``if not hasattr(self, "x"): self.x = ...``, a block that runs at most once in a training."""
    tested = set()
    for test in node.test.values if isinstance(node.test, ast.BoolOp) else [node.test]:
        match = re.fullmatch(r"not hasattr\(self, '(\w+)'\)", ast.unparse(test))
        if not match:
            return []
        tested.add(f"self.{match.group(1)}")
    writes = [t for n in node.body if isinstance(n, ast.Assign) for t in n.targets]
    return writes if tested <= {ast.unparse(t) for t in writes} else []


def _check_only_reads(func: ast.FunctionDef) -> None:
    """Reject a reward that changes the task, because this can also change its score.

    For example, MASA counts the hold time twice if the reward calls ``_get_dones()``
    or writes to ``self.hold_steps``.
    """
    harmless = {id(t) for n in ast.walk(func) if isinstance(n, ast.If) for t in _runs_once(n)}
    for node in ast.walk(func):
        if isinstance(node, ast.Attribute) and node.attr in SCORE_METHODS:
            raise RewardInjectionError(
                f"Proposed reward uses {node.attr}() at line {node.lineno}, which also changes "
                "the evaluation metric; read self.reset_terminated and self.reset_time_outs "
                "to know which episodes end in this step"
            )
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store) and id(node) not in harmless:
            target = node
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            if isinstance(target, ast.Name) and target.id == "self":
                raise RewardInjectionError(
                    f"Proposed reward writes to {ast.unparse(node)} at line {node.lineno}; "
                    "it must only read from self"
                )


def _check_returns_pair(func: ast.FunctionDef) -> None:
    """Reject a reward that does not return ``(total_reward, reward_components)``.

    Without this check, the error would appear only after the training has started.
    """
    returns = [n for n in ast.walk(func) if isinstance(n, ast.Return) and n.value is not None]
    if not returns:
        raise RewardInjectionError("Proposed reward method has no 'return'")

    for node in returns:
        if isinstance(node.value, ast.Tuple) and len(node.value.elts) != 2:
            raise RewardInjectionError(
                f"Proposed reward returns a {len(node.value.elts)}-tuple at line "
                f"{node.lineno}; it must return exactly "
                "(total_reward, reward_components)"
            )

    # Other returns, such as `return result`, are fine next to at least one real pair.
    if not any(isinstance(n.value, ast.Tuple) and len(n.value.elts) == 2 for n in returns):
        raise RewardInjectionError(
            "Proposed reward never returns a (total_reward, reward_components) "
            "pair; every return must be a 2-tuple of the total reward and the "
            "dict of its named components"
        )


def inject_reward(env_source: str, designed_src: str) -> str:
    """Return ``env_source`` with its ``compute_reward`` replaced by the reward of the LLM."""
    original = _find_reward_method(ast.parse(env_source))
    if original is None:
        raise RewardInjectionError(
            f"No class defining {REWARD_METHOD!r} found in env source"
        )

    reward_method = _parse_reward_method(designed_src)

    # Indent the new method like the original one.
    indent = " " * original.col_offset
    rendered = textwrap.indent(
        ast.unparse(ast.fix_missing_locations(reward_method)), indent
    )

    lines = env_source.splitlines()
    start = original.lineno - 1          # 0-based, inclusive
    end = original.end_lineno            # exclusive
    new_lines = lines[:start] + rendered.splitlines() + lines[end:]
    new_source = "\n".join(new_lines) + "\n"

    try:
        check = ast.parse(new_source)
    except SyntaxError as e:
        raise RewardInjectionError(f"Injected source does not parse: {e}") from e
    if _find_reward_method(check) is None:
        raise RewardInjectionError(
            f"Injected source is missing {REWARD_METHOD!r} after splice"
        )
    return new_source
