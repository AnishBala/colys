from test_evaluate import ROW, TRANSCRIPT, completion

from colys.debate_rlvr.train import z3_reward


def test_reward_function_scores_each_completion_and_logs_outcomes():
    logged = {}
    rewards = z3_reward(
        completions=[completion(), completion(verdict="contradicted"), "junk"],
        verdict=[ROW.verdict] * 3,
        transcript=[TRANSCRIPT] * 3,
        log_metric=logged.__setitem__,
        prompts=["ignored"] * 3,
    )
    assert rewards == [1.0, 0.1, 0.0]
    assert logged["outcome/correct"] == 1 / 3
    assert sum(logged.values()) == 1
