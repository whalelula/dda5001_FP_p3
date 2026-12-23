"""Complete the two analysis functions. Each receives already validated input."""


def group_signal(groups):
    """Count all_correct, all_wrong and mixed groups for each training step.

    groups maps (step, question_id) to the binary correctness rewards for that group.
    Return a dict keyed by step. Each value has the three count fields above,
    including zero counts. Count each group once.
    """
    counts = {}
    for (step, _question_id), rewards in groups.items():
        summary = counts.setdefault(step, {"all_correct": 0, "all_wrong": 0, "mixed": 0})
        passed = sum(rewards)
        if passed == len(rewards):
            summary["all_correct"] += 1
        elif passed == 0:
            summary["all_wrong"] += 1
        else:
            summary["mixed"] += 1
    return {step: counts[step] for step in sorted(counts)}


def coverage_transitions(base, grpo):
    """Count retained, gained, lost and neither at the observed eight-draw budget.

    Both inputs map the same question IDs to counts of passing draws. Return
    a dict with all four fields. Also return gained_ids and lost_ids as sorted
    lists to help locate the corresponding rollouts.
    """
    retained = gained = lost = neither = 0
    gained_ids = []
    lost_ids = []
    for question_id in sorted(base):
        base_solved = base[question_id] > 0
        grpo_solved = grpo[question_id] > 0
        if base_solved and grpo_solved:
            retained += 1
        elif grpo_solved:
            gained += 1
            gained_ids.append(question_id)
        elif base_solved:
            lost += 1
            lost_ids.append(question_id)
        else:
            neither += 1
    return {
        "retained": retained,
        "gained": gained,
        "lost": lost,
        "neither": neither,
        "gained_ids": gained_ids,
        "lost_ids": lost_ids,
    }
