import pytest

from eskg.model.config import Config


def test_defaults_are_valid():
    Config().validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_size": 0},
        {"relation_backend": "openie"},
        {"coref_backend": "x"},
        {"coref_num_perm": 65},
        {"run_phases": "1,4"},
        {"evolution_scope": "manifest"},
        {"ner_conf_quantile": 1.5},
    ],
)
def test_invalid_values_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_phases_and_paths():
    cfg = Config(output_dir="out", run_phases="1, 3", snapshot_id="snap")
    assert cfg.phases() == {"1", "3"}
    assert cfg.resolved_store_dir() == "out/store"
    assert cfg.resolved_snapshot_id() == "snap"
