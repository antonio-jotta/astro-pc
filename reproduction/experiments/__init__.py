"""Experiment runners for the paper and supplement."""


def __getattr__(name):
    # The depth trainer's exact source (including this import) identifies its checkpoints.
    if name == "run_campaign":
        from . import run_experiments
        return run_experiments
    raise AttributeError(name)
