"""Command-line interface for the methanol synthesis digital twin."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from .model import SCENARIOS, ProcessConfig, simulate_loop
from .optimization import monte_carlo, optimize_loop, sensitivity_analysis


def _load_config(path: str | None, scenario: str) -> ProcessConfig:
    if path is None:
        return SCENARIOS[scenario]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ProcessConfig(**data)


def _write_json(data: Any, output: str | None) -> None:
    text = json.dumps(data, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _write_csv(rows: list[dict], output: str | None) -> None:
    if not rows:
        raise ValueError("no rows to write")
    fieldnames = list(rows[0].keys())
    if output:
        with Path(output).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="methanol-twin",
        description="Simulate and optimize a syngas-to-methanol synthesis loop.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--scenario",
            choices=sorted(SCENARIOS),
            default="industrial_base",
            help="built-in scenario to use when --config is omitted",
        )
        subparser.add_argument("--config", help="JSON process configuration")
        subparser.add_argument("--output", help="output file; defaults to stdout")

    simulate = subparsers.add_parser("simulate", help="run one loop simulation")
    add_common(simulate)
    simulate.add_argument(
        "--profile", action="store_true", help="include reactor temperature profile"
    )

    scenarios = subparsers.add_parser("scenarios", help="compare all built-in scenarios")
    scenarios.add_argument("--output", help="CSV output file; defaults to stdout")

    optimize = subparsers.add_parser("optimize", help="search operating conditions")
    add_common(optimize)
    optimize.add_argument("--samples", type=int, default=48)
    optimize.add_argument("--seed", type=int, default=7)
    optimize.add_argument(
        "--no-refinement", action="store_true", help="skip local refinement"
    )

    sensitivity = subparsers.add_parser(
        "sensitivity", help="one-at-a-time sensitivity analysis"
    )
    add_common(sensitivity)

    uncertainty = subparsers.add_parser(
        "monte-carlo", help="uncertainty propagation"
    )
    add_common(uncertainty)
    uncertainty.add_argument("--samples", type=int, default=80)
    uncertainty.add_argument("--seed", type=int, default=11)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "scenarios":
        rows = []
        for name, config in SCENARIOS.items():
            result = simulate_loop(config)
            rows.append(
                {
                    "scenario": name,
                    "stoichiometric_number": config.stoichiometric_number(),
                    **result.kpis,
                }
            )
        _write_csv(rows, args.output)
        return 0

    config = _load_config(args.config, args.scenario)
    if args.command == "simulate":
        result = simulate_loop(config)
        _write_json(result.to_dict(include_profiles=args.profile), args.output)
    elif args.command == "optimize":
        result = optimize_loop(
            config,
            samples=args.samples,
            seed=args.seed,
            local_refinement=not args.no_refinement,
        )
        _write_json(result, args.output)
    elif args.command == "sensitivity":
        _write_csv(sensitivity_analysis(config), args.output)
    elif args.command == "monte-carlo":
        _write_json(
            monte_carlo(config, samples=args.samples, seed=args.seed), args.output
        )
    else:  # pragma: no cover - argparse prevents this branch
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
