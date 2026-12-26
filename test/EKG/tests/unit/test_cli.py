import pytest

from eskg.cli import _with_default_command, build_parser, config_from_args


def test_flags_without_subcommand_default_to_run():
    assert _with_default_command(["--sample-size", "10"])[0] == "run"
    assert _with_default_command(["analyze", "--gephi-dir", "x"])[0] == "analyze"


def test_cli_overrides_config_file(repo_root):
    args = build_parser().parse_args(
        [
            "run",
            "--config-file",
            str(repo_root / "configs" / "smoke.json"),
            "--sample-size",
            "7",
            "--no-monitor-resources",
        ]
    )
    cfg = config_from_args(args)
    assert cfg.sample_size == 7
    assert cfg.monitor_resources is False
    assert cfg.relation_backend == "dep"
    cfg.validate()


@pytest.mark.parametrize("name", ["cpu", "gpu", "smoke"])
def test_shipped_configs_are_valid(repo_root, name):
    args = build_parser().parse_args(["run", "--config-file", str(repo_root / "configs" / f"{name}.json")])
    config_from_args(args).validate()
