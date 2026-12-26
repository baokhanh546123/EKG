"""Command line entry point: `eskg run` and `eskg analyze`."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import fields
from typing import Dict, Optional, Sequence

from eskg.jobs.analysis import run_analysis
from eskg.jobs.pipeline import ESKGPipeline
from eskg.model.config import Config
from eskg.utils.io import read_json
from eskg.utils.log import LOGGER, setup_logging

COMMANDS = {"run", "analyze"}


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-file", default=None)
    defaults = Config()
    for item in fields(Config):
        value = getattr(defaults, item.name)
        flag = "--" + item.name.replace("_", "-")
        if item.name == "ner_confidence_thresholds":
            parser.add_argument(flag, type=json.loads, default=None)
        elif isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif isinstance(value, (dict, list)):
            parser.add_argument(flag, type=json.loads, default=None)
        elif isinstance(value, (int, float, str)):
            parser.add_argument(flag, type=type(value), default=None)
        else:
            parser.add_argument(flag, type=str, default=None)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log-level", default="INFO")
    common.add_argument("--log-file", default=None)

    parser = argparse.ArgumentParser(prog="eskg", description="Encyclopedia Small Knowledge Graph pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", parents=[common], help="run the ESKG phases")
    _add_config_arguments(run)

    analyze = sub.add_parser("analyze", parents=[common], help="analyse the Gephi export of a finished run")
    analyze.add_argument("--gephi-dir", required=True)
    analyze.add_argument("--triples-dir", default=None)
    analyze.add_argument("--gexf-path", default=None)
    analyze.add_argument("--report-path", default=None)
    analyze.add_argument("--num-test-edges", type=int, default=100)
    analyze.add_argument("--top-k", type=int, default=10)
    analyze.add_argument("--seed", type=int, default=42)
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    payload: Dict[str, object] = {}
    if args.config_file:
        payload.update(read_json(args.config_file))
    for item in fields(Config):
        value = getattr(args, item.name, None)
        if value is not None:
            payload[item.name] = value
    if payload.get("hf_token") is None and os.environ.get("HF_TOKEN"):
        payload["hf_token"] = os.environ["HF_TOKEN"]
    return Config(**payload)


def _with_default_command(argv: Sequence[str]) -> list:
    items = list(argv)
    if not items or items[0] not in COMMANDS | {"-h", "--help"}:
        items.insert(0, "run")
    return items


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys

    raw = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(_with_default_command(raw))

    if args.command == "analyze":
        setup_logging(args.log_level, args.log_file)
        run_analysis(
            gephi_dir=args.gephi_dir,
            triples_dir=args.triples_dir,
            gexf_path=args.gexf_path,
            report_path=args.report_path,
            num_test_edges=args.num_test_edges,
            k=args.top_k,
            seed=args.seed,
        )
        return 0

    config = config_from_args(args)
    setup_logging(args.log_level, args.log_file or os.path.join(config.output_dir, "eskg.log"))
    pipeline = ESKGPipeline(config)
    pipeline.run()
    LOGGER.info("Run report: %s", pipeline.report.path)
    return 0
