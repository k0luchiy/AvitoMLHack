"""Hooks observe training through the runner. GBDT and NN trainers call the same
events, so logging / early stopping / tracking work identically for both.

Events: before_run(runner) -> after_eval(runner, step, metrics) ... -> after_run(runner, results)
"""


class Hook:
    priority = 50  # lower runs first

    def before_run(self, runner) -> None:
        pass

    def after_eval(self, runner, step: int, metrics: dict) -> None:
        pass

    def after_run(self, runner, results: dict) -> None:
        pass
