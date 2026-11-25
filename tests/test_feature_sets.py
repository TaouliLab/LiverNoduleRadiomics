"""The packaged feature lists agree with the model table of the selection step, and the fold vote of that step."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from livernoduleclf import bundle
from lnstudy import selection


def test_packaged_lists_follow_the_model_table():
    packaged = json.loads(Path(selection.__file__).with_name("feature_sets.json").read_text())
    key_of = {label: key for key, joined in packaged["labels"].items() for label in joined.split(" = ")}
    assert sorted(key_of) == sorted(label for label, _, _ in selection.MODELS.values())       # models with one list share an entry
    lists = {name: packaged["features"][key_of[label]] for name, (label, _, _) in selection.MODELS.items()}
    for name, (_, blocks, parent) in selection.MODELS.items():
        entries = [bundle.feature_entry(column) for column in lists[name]]
        assert {entry.get("sequence", entry["kind"]) for entry in entries} <= set(blocks), name
        assert parent is None or set(lists[parent]) <= set(lists[name]), name


def test_a_feature_needs_three_of_five_folds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    y, groups = np.tile([0, 1], 25), np.repeat(np.arange(25), 2)
    by_call = iter([["a", "b"], ["a", "c"], ["a", "b"], ["b", "c"], ["a", "d"]])

    def in_fold(part, outcome, patients):
        assert len(part) == 40 and len(set(patients)) == 20           # the training lesions of one fold, whole patients
        chosen = next(by_call)
        return chosen, {"size": len(chosen)}

    features, record = selection.select(X, y, groups, parent=["d", "a"], in_fold=in_fold)
    assert features == ["a", "b", "d"] and record["votes"] == {"a": 4, "b": 3, "c": 2, "d": 1}
    assert record["kept"] == ["a", "b"] and record["carried_from_parent"] == ["d"]
