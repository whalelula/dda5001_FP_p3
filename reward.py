"""The same binary answer verifier is used for training and evaluation."""

from functools import lru_cache
import os
from threading import current_thread, main_thread

from math_verify import LatexExtractionConfig, parse, verify


def timeout_seconds():
    # The POSIX Math-Verify timeout uses SIGALRM and cannot run in a Ray executor thread.
    return 5 if os.name == "posix" and current_thread() is main_thread() else 0


@lru_cache(maxsize=2048)
def reference(answer):
    return parse(f"${answer}$", fallback_mode="no_fallback", parsing_timeout=timeout_seconds())


def boxed_answer(response):
    start = response.rfind(r"\boxed{")
    if start == -1:
        return None
    depth = 1
    for end in range(start + len(r"\boxed{"), len(response)):
        depth += (response[end] == "{") - (response[end] == "}")
        if depth == 0:
            return response[start:end + 1]
    return None


def correct(answer, response):
    gold = reference(answer)
    if not gold:
        raise ValueError(f"Unparseable reference answer {answer!r}")
    boxed = boxed_answer(response)
    if boxed is None or len(boxed) > 2048:
        return False
    prediction = parse(f"${boxed}$", extraction_config=[LatexExtractionConfig(
        boxed_match_priority=0, try_extract_without_anchor=False)], fallback_mode="no_fallback",
        parsing_timeout=timeout_seconds())
    return bool(prediction and verify(gold, prediction, timeout_seconds=timeout_seconds()))


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    """verl's custom reward interface. The question ID is included in rollout dumps."""
    return {"score": float(correct(ground_truth, solution_str)), "question_id": extra_info["question_id"]}
