"""TuningSession: one person or program tuning one thing, step by step.

Each step holds the parameters that were tried and what came back. A step's change is not
stored: it is the difference between its ``params`` and the previous step's. Large results
(plots, embeddings) stay outside; ``Step.result`` names them. Needs only the standard
library; persists to ``.json``.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Optional

from manykinds._persistence import (
    NAMESPACE,
    format_metadata,
    validate_metadata,
    validate_provenance,
)
from manykinds.spec import KindSpec


def _json_copy(value, name: str) -> dict:
    """A deep copy of a string-keyed mapping, limited to what JSON can store exactly."""
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a mapping with string keys, got {value!r}")
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must hold plain JSON values: {e}") from e


def _check_text(value, name: str) -> None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {value!r}")


@dataclass(frozen=True)
class Step:
    """One setting that was tried."""

    params: dict  # name -> int, float, str or bool: what was chosen
    result: Optional[str] = None  # reference to what the params produced, e.g. a run id
    # What was measured on the result. Its contents are not decided yet, so any JSON
    # mapping is accepted. Never put measurements in ``params``.
    metrics: dict = field(default_factory=dict)
    n_cells: Optional[int] = None  # how many cells the result was computed on
    reason: Optional[str] = None  # why the previous step was changed to this one
    observation: Optional[str] = None  # what was said about this result
    verdict: Optional[str] = None  # the decision made on this result

    def __post_init__(self):
        object.__setattr__(self, "params", _json_copy(self.params, "params"))
        object.__setattr__(self, "metrics", _json_copy(self.metrics, "metrics"))
        if not self.params:
            raise ValueError("Step needs at least one param")
        for name, value in self.params.items():
            if not isinstance(value, (int, float, str)):  # bool is an int
                raise ValueError(f"param {name!r} must be a number, string or bool, got {value!r}")
        if self.n_cells is not None and (type(self.n_cells) is not int or self.n_cells < 1):
            raise ValueError(f"n_cells must be a positive integer or None, got {self.n_cells!r}")
        for name in ("result", "reason", "observation", "verdict"):
            _check_text(getattr(self, name), name)


@dataclass(frozen=True)
class Accepted:
    """The step that was approved, counted from 1, and what was said about it."""

    step: int
    annotation: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.step) is not int:
            raise ValueError(f"accepted step must be an integer, got {self.step!r}")
        object.__setattr__(self, "annotation", _json_copy(self.annotation, "annotation"))


@dataclass(frozen=True)
class TuningSession:
    """An ordered, non-empty series of steps on one subject, with an optional approval."""

    id: str
    subject: str  # what was tuned, e.g. a dataset id
    steps: tuple[Step, ...]
    actor: Optional[str] = None  # who tuned it: a code, not a personal name
    accepted: Optional[Accepted] = None
    provenance: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "provenance", validate_provenance(self.provenance))
        self.validate()

    def validate(self) -> "TuningSession":
        for name in ("id", "subject"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"TuningSession needs a non-empty string {name}, got {value!r}")
        _check_text(self.actor, "actor")
        if not self.steps or not all(isinstance(s, Step) for s in self.steps):
            raise ValueError("TuningSession needs at least one step, and every step must be a Step")
        names = set(self.steps[0].params)
        for number, step in enumerate(self.steps, start=1):
            if set(step.params) != names:
                raise ValueError(
                    f"every step needs the same params: step 1 has {sorted(names)}, "
                    f"step {number} has {sorted(step.params)}"
                )
        if self.accepted is not None:
            if not isinstance(self.accepted, Accepted):
                raise ValueError(f"accepted must be an Accepted or None, got {self.accepted!r}")
            if not 1 <= self.accepted.step <= len(self.steps):
                raise ValueError(
                    f"accepted step {self.accepted.step} does not exist; "
                    f"the session has steps 1 to {len(self.steps)}"
                )
        return self

    @property
    def accepted_step(self) -> Optional[Step]:
        """The approved step itself, or None if nothing was approved."""
        return None if self.accepted is None else self.steps[self.accepted.step - 1]

    @property
    def _components(self) -> tuple[str, ...]:
        return ("steps",) if self.accepted is None else ("steps", "accepted")

    def require(self, *dims: str, coords: tuple[str, ...] = ()) -> "TuningSession":
        # dims are the session's parts; coords are the names of the tuned params.
        missing = [d for d in dims if d not in self._components]
        if missing:
            raise ValueError(f"requires dims {missing}; got {self._components}")
        params = self.spec().coords
        missing_c = [c for c in coords if c not in params]
        if missing_c:
            raise ValueError(f"requires coords {missing_c}; got {params}")
        return self

    def tagged(self, op_name: str) -> "TuningSession":
        return TuningSession(
            self.id, self.subject, self.steps, self.actor, self.accepted,
            self.provenance + (op_name,),
        )

    def spec(self) -> KindSpec:
        """Structural signature: the parts as dims, the tuned param names as coords."""
        return KindSpec("TuningSession", self._components, tuple(self.steps[0].params))

    @staticmethod
    def _normalize(path: str) -> str:
        if not str(path).endswith(".json"):
            raise ValueError(f"path must end in .json, got {path!r}")
        return str(path)

    def serialize(self, path: str) -> None:
        doc = {NAMESPACE: format_metadata("TuningSession", "json"), **asdict(self)}
        text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)
        with open(self._normalize(path), "w", encoding="utf-8") as f:
            f.write(text + "\n")

    @classmethod
    def load(cls, path):
        with open(cls._normalize(path), encoding="utf-8") as f:
            doc = json.load(f)
        if not isinstance(doc, dict):
            raise ValueError(f"not a TuningSession file: {path!r}")
        validate_metadata(doc.pop(NAMESPACE, None), "TuningSession", ("json",))
        doc["steps"] = [Step(**step) for step in doc["steps"]]
        if doc["accepted"] is not None:
            doc["accepted"] = Accepted(**doc["accepted"])
        return cls(**doc)

    def __repr__(self) -> str:
        accepted = None if self.accepted is None else self.accepted.step
        return (
            f"TuningSession(id={self.id!r}, subject={self.subject!r}, "
            f"steps={len(self.steps)}, accepted={accepted})"
        )
