"""TuningSession: structure checks, the Kind contract, and JSON persistence."""
import json

import pytest

from manykinds import Kind, KindSpec, TuningSession
from manykinds.tuning_session import Accepted, Step


def _toy(**changes) -> TuningSession:
    fields = dict(
        id="web-1",
        subject="SCD-0051",
        actor="expert-03",
        steps=[
            Step({"knn": 100, "t": 12, "decay": 60}, result="SCD-0051"),
            Step({"knn": 10, "t": 12, "decay": 60}, result="SCD-0051_k10", n_cells=20000,
                 reason="Blobs are too far apart.", observation="Plus près ✓", verdict="accept"),
        ],
        accepted=Accepted(2, {"structures": ["clusters"], "n_branches": None}),
    )
    return TuningSession(**{**fields, **changes})


def test_conforms_and_specs_parts_and_param_names():
    s = _toy()
    assert isinstance(s, Kind)
    assert s.spec() == KindSpec("TuningSession", ("steps", "accepted"), ("knn", "t", "decay"))
    assert s.require("steps", "accepted", coords=("knn", "t")) is s


def test_require_rejects_a_missing_approval_or_param():
    with pytest.raises(ValueError, match="requires dims"):
        _toy(accepted=None).require("accepted")
    with pytest.raises(ValueError, match="requires coords"):
        _toy().require(coords=("n_neighbors",))


def test_accepted_step_counts_from_one():
    assert _toy().accepted_step.params["knn"] == 10
    assert _toy(accepted=Accepted(1)).accepted_step.params["knn"] == 100
    assert _toy(accepted=None).accepted_step is None


def test_one_unapproved_step_is_a_valid_session():
    s = _toy(steps=[Step({"t": "auto"})], accepted=None)
    assert s.spec() == KindSpec("TuningSession", ("steps",), ("t",))


def test_tagged_appends_immutably():
    s = _toy()
    assert s.tagged("a").tagged("b").provenance == ("a", "b")
    assert s.provenance == ()


@pytest.mark.parametrize("changes, message", [
    ({"id": ""}, "non-empty string id"),
    ({"subject": None}, "non-empty string subject"),
    ({"actor": 3}, "actor must be"),
    ({"steps": []}, "at least one step"),
    ({"steps": [{"params": {"knn": 5}}]}, "must be a Step"),
    ({"steps": [Step({"knn": 5}), Step({"knn": 5, "t": 1})]}, "same params"),
    ({"accepted": Accepted(0)}, "accepted step 0 does not exist"),
    ({"accepted": Accepted(3)}, "accepted step 3 does not exist"),
    ({"accepted": 2}, "accepted must be"),
    ({"provenance": "load"}, "provenance must be"),
])
def test_invalid_sessions_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _toy(**changes)


@pytest.mark.parametrize("fields, message", [
    ({"params": {}}, "at least one param"),
    ({"params": [("knn", 5)]}, "mapping with string keys"),
    ({"params": {5: "knn"}}, "mapping with string keys"),
    ({"params": {"knn": None}}, "param 'knn' must be"),
    ({"params": {"knn": [5, 10]}}, "param 'knn' must be"),
    ({"params": {"t": float("nan")}}, "plain JSON values"),
    ({"params": {"knn": 5}, "metrics": {"score": float("inf")}}, "plain JSON values"),
    ({"params": {"knn": 5}, "metrics": None}, "metrics must be a mapping"),
    ({"params": {"knn": 5}, "n_cells": 0}, "n_cells"),
    ({"params": {"knn": 5}, "n_cells": True}, "n_cells"),
    ({"params": {"knn": 5}, "reason": 1}, "reason must be"),
])
def test_invalid_steps_are_rejected(fields, message):
    with pytest.raises(ValueError, match=message):
        Step(**fields)


def test_metrics_start_empty_and_are_not_shared():
    a, b = Step({"knn": 5}), Step({"knn": 5})
    assert a.metrics == {} and a.metrics is not b.metrics


def test_editing_the_callers_data_does_not_change_the_session():
    params, annotation = {"knn": 5}, {"structures": ["clusters"]}
    s = _toy(steps=[Step(params)], accepted=Accepted(1, annotation))
    params["knn"] = 99
    annotation["structures"].append("branches")
    assert s.steps[0].params == {"knn": 5}
    assert s.accepted.annotation == {"structures": ["clusters"]}


@pytest.mark.parametrize("session", [
    _toy(provenance=("load", "clean")),
    _toy(accepted=None, actor=None),
    _toy(steps=[Step({"t": "auto", "decay": 0.5, "flag": True}, metrics={"any": {"shape": [1]}})],
         accepted=None),
])
def test_json_round_trip(tmp_path, session):
    path = str(tmp_path / "s.json")
    session.serialize(path)
    assert TuningSession.load(path) == session
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["_manykinds"] == {
        "format": "manykinds", "version": 1, "kind": "TuningSession", "encoding": "json"}


@pytest.mark.parametrize("envelope, message", [
    (None, "unversioned"),
    ({"version": 2}, "unsupported manykinds format version"),
    ({"kind": "Table"}, "expected kind TuningSession"),
])
def test_load_rejects_other_formats(tmp_path, envelope, message):
    path = tmp_path / "s.json"
    _toy().serialize(str(path))
    doc = json.loads(path.read_text(encoding="utf-8"))
    if envelope is None:
        del doc["_manykinds"]
    else:
        doc["_manykinds"].update(envelope)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        TuningSession.load(str(path))


def test_load_validates_the_contents(tmp_path):
    path = tmp_path / "s.json"
    _toy().serialize(str(path))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["accepted"]["step"] = 9
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="does not exist"):
        TuningSession.load(str(path))


@pytest.mark.parametrize("op", ["serialize", "load"])
def test_path_must_be_json(op):
    with pytest.raises(ValueError, match="must end in .json"):
        getattr(_toy(), op)("session.npz")
