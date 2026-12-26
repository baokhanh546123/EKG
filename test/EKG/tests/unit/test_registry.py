import pandas as pd

from eskg.tasks.evolution.registry import DocumentRegistry


def _current(*rows):
    return pd.DataFrame(rows, columns=["document_id", "content_hash", "title", "source_link"])


def _plan(registry, current, snapshot, fingerprint):
    return registry.plan(registry.load(), current, [], [], snapshot, fingerprint, removal_on_missing=False)


def test_registry_lifecycle(tmp_path):
    registry = DocumentRegistry(str(tmp_path))

    plan, updated = _plan(registry, _current(("1", "h1", "A", "u1"), ("2", "h2", "B", "u2")), "s1", "fp")
    assert sorted(plan.new_ids) == ["1", "2"]
    registry.save(updated)

    plan, updated = _plan(registry, _current(("1", "h1", "A", "u1"), ("2", "h2x", "B", "u2")), "s2", "fp")
    assert plan.changed_ids == ["2"] and plan.unchanged_ids == ["1"]
    registry.save(updated)

    plan, _ = _plan(registry, _current(("1", "h1", "A", "u1"), ("2", "h2x", "B", "u2")), "s3", "fp2")
    assert sorted(plan.reprocess_ids) == ["1", "2"]
    assert plan.ids_to_process() == ["1", "2"]
