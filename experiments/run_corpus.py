#!/usr/bin/env python3
"""Validate a prompt corpus and delegate all streaming measurement to Rust."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Sequence


SCHEMA_VERSION = 1
DEFAULT_RUN_ID = "speculation-autopsy-01"


@dataclass(frozen=True)
class RunConfig:
    prompts: Path
    bench: Path
    url: str
    model: str
    requests: int
    warmup: int
    max_tokens: int
    seed: int
    run_id: str
    output: Path


def validate_prompt_corpus(path: Path) -> list[dict[str, object]]:
    """Load and validate the complete corpus before an expensive benchmark starts."""
    records: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    try:
        contents = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: prompt corpus is not valid UTF-8") from error

    for line_number, line in enumerate(contents.splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{path}:{line_number}: empty JSONL line")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: each line must be a JSON object")
        for field in ("id", "category", "prompt"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{path}:{line_number}: {field} must be a non-empty string"
                )
        prompt_id = str(record["id"])
        if prompt_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate id {prompt_id!r}")
        seen_ids.add(prompt_id)
        max_tokens = record.get("max_tokens")
        if max_tokens is not None and (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError(
                f"{path}:{line_number}: max_tokens must be a positive integer"
            )
        records.append(record)

    if not records:
        raise ValueError(f"{path}: prompt corpus must contain at least one record")
    return records


def validate_raw_output(
    path: Path,
    *,
    expected_records: int,
    run_id: str,
    seed: int,
) -> int:
    """Validate the Rust-owned record envelope without duplicating SSE parsing."""
    records = 0
    pair_members: dict[int, set[tuple[int, str]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty JSONL line")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid benchmark JSON: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            if record.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"{path}:{line_number}: unsupported schema_version")
            if record.get("run_id") != run_id or record.get("seed") != seed:
                raise ValueError(f"{path}:{line_number}: run metadata mismatch")
            mode = record.get("mode")
            if mode not in {"baseline", "speculative"}:
                raise ValueError(f"{path}:{line_number}: invalid mode")
            if not isinstance(record.get("status"), str) or not record["status"]:
                raise ValueError(f"{path}:{line_number}: invalid status")
            sequence = record.get("sequence")
            order = record.get("order")
            if (
                isinstance(sequence, bool)
                or not isinstance(sequence, int)
                or sequence < 0
                or order not in {0, 1}
            ):
                raise ValueError(f"{path}:{line_number}: invalid ordering metadata")
            member = (int(order), str(mode))
            members = pair_members.setdefault(sequence, set())
            if member in members:
                raise ValueError(f"{path}:{line_number}: duplicate pair member")
            members.add(member)
            records += 1

    if records != expected_records:
        raise ValueError(
            f"{path}: expected {expected_records} records, found {records}"
        )
    for sequence, members in pair_members.items():
        if {order for order, _ in members} != {0, 1} or {
            mode for _, mode in members
        } != {"baseline", "speculative"}:
            raise ValueError(f"{path}: sequence {sequence} is not a complete pair")
    return records


def benchmark_command(config: RunConfig, temporary_output: Path) -> list[str]:
    return [
        str(config.bench),
        "--prompts",
        str(config.prompts),
        "--url",
        config.url,
        "--model",
        config.model,
        "--requests",
        str(config.requests),
        "--warmup",
        str(config.warmup),
        "--max-tokens",
        str(config.max_tokens),
        "--seed",
        str(config.seed),
        "--run-id",
        config.run_id,
        "--jsonl",
        str(temporary_output),
        "--json",
    ]


def run_corpus(
    config: RunConfig,
    *,
    runner: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
) -> int:
    prompts = validate_prompt_corpus(config.prompts)
    if not config.bench.is_file():
        raise ValueError(
            f"benchmark binary not found at {config.bench}; build it with "
            "cargo build --release --bin spec-proxy-bench"
        )

    config.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{config.output.name}.runner-",
        dir=config.output.parent,
    )
    os.close(descriptor)
    temporary_output = Path(temporary_name)
    temporary_output.unlink()
    command = benchmark_command(config, temporary_output)
    expected_records = len(prompts) * config.requests * 2
    print(
        f"validated {len(prompts)} prompts; expecting {expected_records} measured records",
        file=sys.stderr,
    )

    try:
        completed = runner(command, env=os.environ.copy())
        publishable = False
        if temporary_output.is_file():
            try:
                validate_raw_output(
                    temporary_output,
                    expected_records=expected_records,
                    run_id=config.run_id,
                    seed=config.seed,
                )
                publishable = True
            except ValueError as error:
                print(f"benchmark output validation failed: {error}", file=sys.stderr)

        if publishable:
            os.replace(temporary_output, config.output)
            print(f"published raw samples to {config.output}", file=sys.stderr)
        if completed.returncode != 0:
            print(
                f"Rust benchmark exited with status {completed.returncode}",
                file=sys.stderr,
            )
            return completed.returncode
        if not publishable:
            raise ValueError("Rust benchmark succeeded without a complete valid raw output")
        return 0
    finally:
        temporary_output.unlink(missing_ok=True)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def nonnegative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Validate a prompt corpus and run the Rust measurement engine."
    )
    parser.add_argument("--prompts", type=Path, default=Path("experiments/prompts.jsonl"))
    parser.add_argument("--bench", type=Path, default=Path("target/release/spec-proxy-bench"))
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=positive_integer, default=30)
    parser.add_argument("--warmup", type=nonnegative_integer, default=10)
    parser.add_argument("--max-tokens", type=positive_integer, default=128)
    parser.add_argument("--seed", type=nonnegative_integer, default=42)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/speculation-autopsy-01/raw-samples.jsonl"),
    )
    namespace = parser.parse_args(argv)
    if not namespace.model.strip():
        parser.error("--model must not be empty")
    if not namespace.run_id.strip():
        parser.error("--run-id must not be empty")
    return RunConfig(**vars(namespace))


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run_corpus(parse_args(argv))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
