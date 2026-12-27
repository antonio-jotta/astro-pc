"""Read-only descriptions of work. Only the CLI dispatches subprocesses."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from reproduction.experiments.run_experiments import Evaluation, Training

from .registry import ROOT, Experiment


@dataclass(frozen=True)
class Isolated:
    """A training whose numerical divergence (divergence.EXIT_CODE) ends only its own task."""
    key: str
    path: Path
    record: Callable[[], dict]  # validated record; raises if missing or invalid
    blocks: tuple[str, ...] = ()


@dataclass
class Plan:
    experiment: Experiment
    out: Path
    seeds: tuple[int, ...] = ()
    models: tuple[str, ...] = ()
    custom: bool = False
    tasks: dict[str, str] = field(default_factory=dict)
    commands: list[list[str]] = field(default_factory=list)
    evaluations: dict[int, Evaluation] = field(default_factory=dict)
    trainings: dict[int, Training] = field(default_factory=dict)
    isolated: dict[int, Isolated] = field(default_factory=dict)
    failures: list[tuple[Isolated, dict]] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    predecessors: frozenset[str] = frozenset()
    before_run: Callable[[], None] | None = None

    def record(self, key: str, complete: bool, started: bool, diverged: bool = False) -> None:
        self.tasks[key] = ("completed" if complete else "diverged" if diverged
                           else "incomplete" if started else "pending")

    def require(self, *paths: Path) -> None:
        for path in paths:
            if not path.is_file():
                self.blockers.append(f"Missing file: {path}")

    def command(self, script: Path, *args: object) -> None:
        self.require(script)
        self.commands.append([str(script), *map(str, args)])

    def module(self, name: str, *args: object) -> None:
        self.require(ROOT.joinpath(*name.split(".")).with_suffix(".py"))
        self.commands.append(["-m", name, *map(str, args)])

    @property
    def seed_label(self) -> str:
        if not self.seeds or self.seeds == self.experiment.selectable:
            return self.experiment.seeds
        if len(self.seeds) > 2 and all(b == a + 1 for a, b in zip(self.seeds, self.seeds[1:])):
            return f"{self.seeds[0]}–{self.seeds[-1]}"
        return ", ".join(map(str, self.seeds))

    def show(self, verbose: bool = False) -> None:
        exp = self.experiment
        print(f"Experiment: {exp.name} ({exp.code}) — {exp.description}")
        print("Selection:", "custom" if self.custom else "reference")
        print("Seeds:", self.seed_label)
        print("Variants:", ", ".join(self.models) or exp.models)
        print("Configuration:", exp.config)
        print("Implementation:", exp.implementation)
        print("Dependencies:", exp.dependencies)
        print("Output directory:", self.out)
        print("Outputs:", exp.outputs)
        print("Device:", exp.hardware)
        states = list(self.tasks.values())
        unit = "task" if len(states) == 1 else "tasks"
        diverged = states.count("diverged")
        print(f"Total: {len(states)} {unit} | Completed: {states.count('completed')} | "
              f"Incomplete: {states.count('incomplete')} | Pending: {states.count('pending')}"
              + (f" | Diverged: {diverged}" if diverged else ""))
        for note in self.notes:
            print(note)
        if verbose:
            for key, state in self.tasks.items():
                print(f"  {key}: {state}")
        messages = list(dict.fromkeys(self.blockers))
        limit = len(messages) if verbose or exp.members else 5
        for message in messages[:limit]:
            print(f"Blocker: {message}")
        if len(messages) > limit:
            print(f"Additional blockers: {len(messages) - limit}. Use --verbose to see all of them.")
