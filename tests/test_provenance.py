"""The inputs recorded for the processing of the runs (esper.provenance)."""

from __future__ import annotations

import pandas as pd

from esper import db
from esper.processing.config import processing_config
from esper.provenance import (
    IDENTIFICATION,
    RETENTION_INDEX,
    current_inputs,
    input_hash,
)
from esper.retention_index import store_references


def test_what_changes_the_inputs(tmp_path):
    con = db.connect(tmp_path, create=True)
    target = processing_config({"method": "target"})
    with_ri = processing_config({"method": "target", "retention_index": True})
    before = current_inputs(con, target)
    assert RETENTION_INDEX not in before
    now = current_inputs(con, with_ri)
    # retention indices switched on: the identification changes too
    assert input_hash(now[IDENTIFICATION]) != input_hash(before[IDENTIFICATION])
    store_references(
        con, pd.DataFrame({"name": ["Kr", "Xe-A"], "ri": [25.0, 75.0], "note": None})
    )
    refs = input_hash(current_inputs(con, with_ri)[RETENTION_INDEX])
    assert refs != input_hash(now[RETENTION_INDEX])
    # a note of a reference: not an input
    with con:
        con.execute("UPDATE ri_reference SET note = 'checked'")
    assert input_hash(current_inputs(con, with_ri)[RETENTION_INDEX]) == refs
    con.close()


def test_unreadable_libraries_are_not_known(tmp_path):
    """Suspect screening with its peaksdb missing (e.g. not mounted): no identification
    inputs, so that no run looks outdated by it."""
    con = db.connect(tmp_path, create=True)
    config = processing_config(
        {"method": "suspect", "suspect": {"peaksdb": str(tmp_path / "none")}}
    )
    assert IDENTIFICATION not in current_inputs(con, config)
    con.close()
