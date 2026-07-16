#!/usr/bin/env python3
"""Analyze schema-versioned benchmark records and generate a Markdown evidence bundle."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import html
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
from typing import Callable, Iterable, Sequence


SCHEMA_VERSION = 1
MODES = ("baseline", "speculative")
MODE_COLORS = {"baseline": "#2563eb", "speculative": "#dc2626"}


@dataclass(frozen=True)
class Record:
    run_id: str
    seed: int
    sequence: int
    prompt_id: str
    category: str
    round: int
    order: int
    mode: str
    status: str
    error_kind: str | None
    http_status: int | None
    requested_max_tokens: int | None
    time_to_headers_ms: float | None
    time_to_first_byte_ms: float | None
    time_to_first_output_delta_ms: float | None
    total_ms: float
    completion_tokens: int | None
    output_chars: int | None


@dataclass(frozen=True)
class Pair:
    sequence: int
    prompt_id: str
    category: str
    round: int
    baseline_ms: float
    speculative_ms: float
    first_output_difference_ms: float
    first_output_ratio: float
    baseline_total_ms: float
    speculative_total_ms: float
    total_difference_ms: float
    total_ratio: float
    mean_completion_tokens: float | None
    completion_tokens_match: bool | None
    output_chars_match: bool | None


def _nonnegative_number(
    record: dict[str, object], field: str, source: str, line_number: int, *, required: bool
) -> float | None:
    value = record.get(field)
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source}:{line_number}: {field} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{source}:{line_number}: {field} must be finite and non-negative")
    return value


def _nonnegative_integer(
    record: dict[str, object], field: str, source: str, line_number: int
) -> int | None:
    value = record.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{source}:{line_number}: {field} must be a non-negative integer")
    return value


def load_records(path: Path) -> list[Record]:
    records: list[Record] = []
    seen: set[tuple[str, int, str]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty JSONL line")
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(raw, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            if raw.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"{path}:{line_number}: unsupported schema_version")

            string_fields = ("run_id", "prompt_id", "category", "mode", "status")
            for field in string_fields:
                if not isinstance(raw.get(field), str) or not str(raw[field]).strip():
                    raise ValueError(f"{path}:{line_number}: {field} must be non-empty")
            if raw["mode"] not in MODES:
                raise ValueError(f"{path}:{line_number}: invalid mode {raw['mode']!r}")

            integer_fields = ("seed", "sequence", "round", "order")
            integers: dict[str, int] = {}
            for field in integer_fields:
                value = raw.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"{path}:{line_number}: {field} must be a non-negative integer"
                    )
                integers[field] = value
            if integers["order"] not in {0, 1}:
                raise ValueError(f"{path}:{line_number}: order must be 0 or 1")

            status = str(raw["status"])
            first_output = _nonnegative_number(
                raw,
                "time_to_first_output_delta_ms",
                str(path),
                line_number,
                required=status == "success",
            )
            record = Record(
                run_id=str(raw["run_id"]),
                seed=integers["seed"],
                sequence=integers["sequence"],
                prompt_id=str(raw["prompt_id"]),
                category=str(raw["category"]),
                round=integers["round"],
                order=integers["order"],
                mode=str(raw["mode"]),
                status=status,
                error_kind=(
                    str(raw["error_kind"])
                    if isinstance(raw.get("error_kind"), str)
                    else None
                ),
                http_status=_nonnegative_integer(raw, "http_status", str(path), line_number),
                requested_max_tokens=_nonnegative_integer(
                    raw, "requested_max_tokens", str(path), line_number
                ),
                time_to_headers_ms=_nonnegative_number(
                    raw,
                    "time_to_headers_ms",
                    str(path),
                    line_number,
                    required=status == "success",
                ),
                time_to_first_byte_ms=_nonnegative_number(
                    raw,
                    "time_to_first_byte_ms",
                    str(path),
                    line_number,
                    required=status == "success",
                ),
                time_to_first_output_delta_ms=first_output,
                total_ms=float(
                    _nonnegative_number(
                        raw, "total_ms", str(path), line_number, required=True
                    )
                ),
                completion_tokens=_nonnegative_integer(
                    raw, "completion_tokens", str(path), line_number
                ),
                output_chars=_nonnegative_integer(raw, "output_chars", str(path), line_number),
            )
            key = (record.run_id, record.sequence, record.mode)
            if key in seen:
                raise ValueError(f"{path}:{line_number}: duplicate mode within sequence")
            seen.add(key)
            records.append(record)

    if not records:
        raise ValueError(f"{path}: no records")
    run_ids = {record.run_id for record in records}
    seeds = {record.seed for record in records}
    if len(run_ids) != 1 or len(seeds) != 1:
        raise ValueError(f"{path}: records must contain one run_id and one seed")
    return records


def load_manifest(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported manifest schema_version")
    return manifest


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]


def distribution(values: Iterable[float]) -> dict[str, float | int] | None:
    values = list(values)
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def bootstrap_interval(
    values: Sequence[float],
    *,
    iterations: int,
    seed: int,
    statistic: Callable[[Iterable[float]], float] = lambda sample: percentile(sample, 0.50),
) -> tuple[float, float] | None:
    if not values:
        return None
    generator = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sample = [values[generator.randrange(len(values))] for _ in values]
        estimates.append(statistic(sample))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def successful_records(records: Iterable[Record]) -> list[Record]:
    return [record for record in records if record.status == "success"]


def build_pairs(records: Iterable[Record]) -> tuple[list[Pair], int]:
    grouped: dict[int, dict[str, Record]] = defaultdict(dict)
    for record in records:
        grouped[record.sequence][record.mode] = record

    pairs: list[Pair] = []
    excluded = 0
    for sequence, modes in sorted(grouped.items()):
        if set(modes) != set(MODES):
            excluded += 1
            continue
        baseline = modes["baseline"]
        speculative = modes["speculative"]
        if (
            baseline.status != "success"
            or speculative.status != "success"
            or baseline.time_to_first_output_delta_ms is None
            or speculative.time_to_first_output_delta_ms is None
            or speculative.time_to_first_output_delta_ms <= 0
        ):
            excluded += 1
            continue
        if (
            baseline.prompt_id != speculative.prompt_id
            or baseline.round != speculative.round
            or baseline.category != speculative.category
        ):
            raise ValueError(f"sequence {sequence}: pair metadata does not match")
        token_counts = [
            value
            for value in (baseline.completion_tokens, speculative.completion_tokens)
            if value is not None
        ]
        pairs.append(
            Pair(
                sequence=sequence,
                prompt_id=baseline.prompt_id,
                category=baseline.category,
                round=baseline.round,
                baseline_ms=baseline.time_to_first_output_delta_ms,
                speculative_ms=speculative.time_to_first_output_delta_ms,
                first_output_difference_ms=(
                    speculative.time_to_first_output_delta_ms
                    - baseline.time_to_first_output_delta_ms
                ),
                first_output_ratio=(
                    baseline.time_to_first_output_delta_ms
                    / speculative.time_to_first_output_delta_ms
                ),
                baseline_total_ms=baseline.total_ms,
                speculative_total_ms=speculative.total_ms,
                total_difference_ms=speculative.total_ms - baseline.total_ms,
                total_ratio=baseline.total_ms / speculative.total_ms,
                mean_completion_tokens=(statistics.fmean(token_counts) if token_counts else None),
                completion_tokens_match=(
                    baseline.completion_tokens == speculative.completion_tokens
                    if baseline.completion_tokens is not None
                    and speculative.completion_tokens is not None
                    else None
                ),
                output_chars_match=(
                    baseline.output_chars == speculative.output_chars
                    if baseline.output_chars is not None
                    and speculative.output_chars is not None
                    else None
                ),
            )
        )
    return pairs, excluded


def mode_summary(records: Sequence[Record], mode: str) -> dict[str, object]:
    selected = [record for record in records if record.mode == mode]
    successes = successful_records(selected)
    failures = Counter(record.status for record in selected if record.status != "success")
    output_rates = [
        record.completion_tokens / (record.total_ms / 1_000.0)
        for record in successes
        if record.completion_tokens is not None and record.total_ms > 0
    ]
    return {
        "mode": mode,
        "samples": len(selected),
        "successes": len(successes),
        "failures": len(selected) - len(successes),
        "failure_counts": dict(sorted(failures.items())),
        "time_to_headers_ms": distribution(
            record.time_to_headers_ms
            for record in successes
            if record.time_to_headers_ms is not None
        ),
        "time_to_first_byte_ms": distribution(
            record.time_to_first_byte_ms
            for record in successes
            if record.time_to_first_byte_ms is not None
        ),
        "time_to_first_output_delta_ms": distribution(
            record.time_to_first_output_delta_ms
            for record in successes
            if record.time_to_first_output_delta_ms is not None
        ),
        "total_ms": distribution(record.total_ms for record in successes),
        "completion_tokens": distribution(
            float(record.completion_tokens)
            for record in successes
            if record.completion_tokens is not None
        ),
        "end_to_end_output_tokens_per_second": distribution(output_rates),
    }


def pair_summary(
    pairs: Sequence[Pair], *, bootstrap_iterations: int, seed: int
) -> dict[str, object]:
    first_output_differences = [pair.first_output_difference_ms for pair in pairs]
    first_output_ratios = [pair.first_output_ratio for pair in pairs]
    total_differences = [pair.total_difference_ms for pair in pairs]
    total_ratios = [pair.total_ratio for pair in pairs]
    completion_comparisons = [
        pair.completion_tokens_match
        for pair in pairs
        if pair.completion_tokens_match is not None
    ]
    output_char_comparisons = [
        pair.output_chars_match for pair in pairs if pair.output_chars_match is not None
    ]
    return {
        "pairs": len(pairs),
        "first_output_wins": sum(value < 0 for value in first_output_differences),
        "first_output_losses": sum(value > 0 for value in first_output_differences),
        "total_wins": sum(value < 0 for value in total_differences),
        "total_losses": sum(value > 0 for value in total_differences),
        "first_output_difference_ms": distribution(first_output_differences),
        "first_output_ratio": distribution(first_output_ratios),
        "first_output_difference_median_bootstrap_95_ci": bootstrap_interval(
            first_output_differences, iterations=bootstrap_iterations, seed=seed
        ),
        "first_output_ratio_median_bootstrap_95_ci": bootstrap_interval(
            first_output_ratios,
            iterations=bootstrap_iterations,
            seed=seed ^ 0x5EED_5EED,
        ),
        "total_difference_ms": distribution(total_differences),
        "total_ratio": distribution(total_ratios),
        "total_difference_median_bootstrap_95_ci": bootstrap_interval(
            total_differences,
            iterations=bootstrap_iterations,
            seed=seed ^ 0x7070_7070,
        ),
        "total_ratio_median_bootstrap_95_ci": bootstrap_interval(
            total_ratios,
            iterations=bootstrap_iterations,
            seed=seed ^ 0xA11C_E123,
        ),
        "completion_token_count_comparisons": len(completion_comparisons),
        "completion_token_count_matches": sum(completion_comparisons),
        "output_char_count_comparisons": len(output_char_comparisons),
        "output_char_count_matches": sum(output_char_comparisons),
    }


def category_summaries(records: Sequence[Record], pairs: Sequence[Pair]) -> list[dict[str, object]]:
    categories = sorted({record.category for record in records})
    output = []
    for category in categories:
        category_records = [record for record in records if record.category == category]
        category_pairs = [pair for pair in pairs if pair.category == category]
        baseline_values = [
            record.time_to_first_output_delta_ms
            for record in category_records
            if record.mode == "baseline"
            and record.status == "success"
            and record.time_to_first_output_delta_ms is not None
        ]
        speculative_values = [
            record.time_to_first_output_delta_ms
            for record in category_records
            if record.mode == "speculative"
            and record.status == "success"
            and record.time_to_first_output_delta_ms is not None
        ]
        output.append(
            {
                "category": category,
                "pairs": len(category_pairs),
                "baseline": distribution(baseline_values),
                "speculative": distribution(speculative_values),
                "paired_first_output_difference_ms": distribution(
                    pair.first_output_difference_ms for pair in category_pairs
                ),
                "paired_first_output_ratio": distribution(
                    pair.first_output_ratio for pair in category_pairs
                ),
                "paired_total_difference_ms": distribution(
                    pair.total_difference_ms for pair in category_pairs
                ),
                "paired_total_ratio": distribution(
                    pair.total_ratio for pair in category_pairs
                ),
            }
        )
    return output


def output_length_bin(tokens: int) -> str:
    if tokens <= 32:
        return "1–32"
    if tokens <= 64:
        return "33–64"
    if tokens <= 128:
        return "65–128"
    return "129+"


def output_length_summaries(records: Sequence[Record]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in successful_records(records):
        if record.completion_tokens is not None:
            grouped[(output_length_bin(record.completion_tokens), record.mode)].append(record)

    bin_order = {"1–32": 0, "33–64": 1, "65–128": 2, "129+": 3}
    output = []
    for (length_bin, mode), selected in sorted(
        grouped.items(), key=lambda item: (bin_order[item[0][0]], item[0][1])
    ):
        rates = [
            record.completion_tokens / (record.total_ms / 1_000.0)
            for record in selected
            if record.completion_tokens is not None and record.total_ms > 0
        ]
        output.append(
            {
                "output_tokens": length_bin,
                "mode": mode,
                "samples": len(selected),
                "first_output_ms": distribution(
                    record.time_to_first_output_delta_ms
                    for record in selected
                    if record.time_to_first_output_delta_ms is not None
                ),
                "total_ms": distribution(record.total_ms for record in selected),
                "end_to_end_output_tokens_per_second": distribution(rates),
            }
        )
    return output


def analyze(
    records: Sequence[Record], *, bootstrap_iterations: int = 10_000, seed: int = 42
) -> dict[str, object]:
    pairs, excluded_pairs = build_pairs(records)
    return {
        "run_id": records[0].run_id,
        "record_seed": records[0].seed,
        "records": len(records),
        "modes": [mode_summary(records, mode) for mode in MODES],
        "pairs": pairs,
        "excluded_pairs": excluded_pairs,
        "paired": pair_summary(
            pairs, bootstrap_iterations=bootstrap_iterations, seed=seed
        ),
        "categories": category_summaries(records, pairs),
        "output_lengths": output_length_summaries(records),
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
    }


def _svg_document(title: str, description: str, body: str, *, width: int = 900, height: int = 520) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">{html.escape(title)}</title>
<desc id="desc">{html.escape(description)}</desc>
<rect width="100%" height="100%" fill="#ffffff"/>
<style>text{{font-family:system-ui,-apple-system,sans-serif;fill:#1f2937}}.axis{{stroke:#6b7280;stroke-width:1}}.grid{{stroke:#e5e7eb;stroke-width:1}}.label{{font-size:12px}}.title{{font-size:20px;font-weight:600}}.legend{{font-size:13px}}</style>
{body}
</svg>
"""


def ttft_distribution_svg(records: Sequence[Record]) -> str | None:
    series = {
        mode: sorted(
            record.time_to_first_output_delta_ms
            for record in records
            if record.mode == mode
            and record.status == "success"
            and record.time_to_first_output_delta_ms is not None
        )
        for mode in MODES
    }
    if not any(series.values()):
        return None
    width, height = 900, 520
    left, right, top, bottom = 85, 40, 65, 70
    plot_width, plot_height = width - left - right, height - top - bottom
    maximum = max(value for values in series.values() for value in values)
    x_max = max(1.0, maximum * 1.05)
    x = lambda value: left + value / x_max * plot_width
    y = lambda value: top + (1.0 - value) * plot_height
    elements = [
        '<text x="85" y="32" class="title">First generated-output delta distribution</text>'
    ]
    for index in range(6):
        fraction = index / 5
        x_pos = x(x_max * fraction)
        elements.append(
            f'<line x1="{x_pos:.1f}" y1="{top}" x2="{x_pos:.1f}" y2="{top + plot_height}" class="grid"/>'
        )
        elements.append(
            f'<text x="{x_pos:.1f}" y="{height - 42}" text-anchor="middle" class="label">{x_max * fraction:.0f}</text>'
        )
        y_pos = y(fraction)
        elements.append(
            f'<line x1="{left}" y1="{y_pos:.1f}" x2="{left + plot_width}" y2="{y_pos:.1f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 12}" y="{y_pos + 4:.1f}" text-anchor="end" class="label">{fraction:.1f}</text>'
        )
    elements.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" class="axis"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" class="axis"/>',
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 12}" text-anchor="middle" class="label">milliseconds from request start</text>',
            f'<text x="18" y="{top + plot_height / 2:.1f}" transform="rotate(-90 18 {top + plot_height / 2:.1f})" text-anchor="middle" class="label">empirical cumulative fraction</text>',
        ]
    )
    for legend_index, mode in enumerate(MODES):
        values = series[mode]
        if not values:
            continue
        points = [(x(0), y(0.0))]
        previous_fraction = 0.0
        for index, value in enumerate(values, start=1):
            fraction = index / len(values)
            points.append((x(value), y(previous_fraction)))
            points.append((x(value), y(fraction)))
            previous_fraction = fraction
        path = " ".join(
            ("M" if index == 0 else "L") + f" {x_pos:.1f} {y_pos:.1f}"
            for index, (x_pos, y_pos) in enumerate(points)
        )
        color = MODE_COLORS[mode]
        elements.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        legend_x = 640 + legend_index * 125
        elements.append(
            f'<line x1="{legend_x}" y1="31" x2="{legend_x + 24}" y2="31" stroke="{color}" stroke-width="3"/>'
        )
        elements.append(
            f'<text x="{legend_x + 30}" y="35" class="legend">{mode}</text>'
        )
    return _svg_document(
        "First generated-output delta distribution",
        "Empirical cumulative distributions of client-observed first generated-output SSE delta latency by route mode.",
        "\n".join(elements),
        width=width,
        height=height,
    )


def latency_by_output_length_svg(records: Sequence[Record]) -> str | None:
    points = [
        record
        for record in successful_records(records)
        if record.completion_tokens is not None
    ]
    if not points:
        return None
    width, height = 900, 520
    left, right, top, bottom = 85, 40, 65, 70
    plot_width, plot_height = width - left - right, height - top - bottom
    x_max = max(1.0, max(record.completion_tokens or 0 for record in points) * 1.05)
    y_max = max(1.0, max(record.total_ms for record in points) * 1.05)
    x = lambda value: left + value / x_max * plot_width
    y = lambda value: top + (1.0 - value / y_max) * plot_height
    elements = [
        '<text x="85" y="32" class="title">Total latency by reported completion length</text>'
    ]
    for index in range(6):
        fraction = index / 5
        x_pos = x(x_max * fraction)
        y_pos = y(y_max * fraction)
        elements.extend(
            [
                f'<line x1="{x_pos:.1f}" y1="{top}" x2="{x_pos:.1f}" y2="{top + plot_height}" class="grid"/>',
                f'<text x="{x_pos:.1f}" y="{height - 42}" text-anchor="middle" class="label">{x_max * fraction:.0f}</text>',
                f'<line x1="{left}" y1="{y_pos:.1f}" x2="{left + plot_width}" y2="{y_pos:.1f}" class="grid"/>',
                f'<text x="{left - 12}" y="{y_pos + 4:.1f}" text-anchor="end" class="label">{y_max * fraction:.0f}</text>',
            ]
        )
    elements.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" class="axis"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" class="axis"/>',
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 12}" text-anchor="middle" class="label">reported completion tokens</text>',
            f'<text x="18" y="{top + plot_height / 2:.1f}" transform="rotate(-90 18 {top + plot_height / 2:.1f})" text-anchor="middle" class="label">total request latency (ms)</text>',
        ]
    )
    for record in points:
        elements.append(
            f'<circle cx="{x(record.completion_tokens or 0):.1f}" cy="{y(record.total_ms):.1f}" r="4" fill="{MODE_COLORS[record.mode]}" fill-opacity="0.62"/>'
        )
    for legend_index, mode in enumerate(MODES):
        legend_x = 640 + legend_index * 125
        elements.append(
            f'<circle cx="{legend_x + 8}" cy="31" r="5" fill="{MODE_COLORS[mode]}"/>'
        )
        elements.append(
            f'<text x="{legend_x + 20}" y="35" class="legend">{mode}</text>'
        )
    return _svg_document(
        "Total latency by reported completion length",
        "Client-observed total request latency plotted against completion_tokens reported by the engine.",
        "\n".join(elements),
        width=width,
        height=height,
    )


def crossover_svg(categories: Sequence[dict[str, object]]) -> str | None:
    bars = []
    for category in categories:
        differences = category.get("paired_total_difference_ms")
        if isinstance(differences, dict):
            bars.append((str(category["category"]), float(differences["p50"])))
    if not bars:
        return None
    width, height = 900, 520
    left, right, top, bottom = 85, 40, 65, 120
    plot_width, plot_height = width - left - right, height - top - bottom
    maximum = max(1.0, max(abs(value) for _, value in bars) * 1.15)
    y = lambda value: top + (maximum - value) / (2 * maximum) * plot_height
    zero = y(0)
    slot = plot_width / len(bars)
    elements = [
        '<text x="85" y="32" class="title">Total-latency crossover by prompt category</text>'
    ]
    for index in range(5):
        value = -maximum + (2 * maximum * index / 4)
        y_pos = y(value)
        elements.append(
            f'<line x1="{left}" y1="{y_pos:.1f}" x2="{left + plot_width}" y2="{y_pos:.1f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 12}" y="{y_pos + 4:.1f}" text-anchor="end" class="label">{value:.0f}</text>'
        )
    elements.append(
        f'<line x1="{left}" y1="{zero:.1f}" x2="{left + plot_width}" y2="{zero:.1f}" stroke="#111827" stroke-width="1.5"/>'
    )
    for index, (category, value) in enumerate(bars):
        center = left + slot * (index + 0.5)
        bar_width = min(78.0, slot * 0.62)
        value_y = y(value)
        bar_y = min(zero, value_y)
        bar_height = max(1.0, abs(zero - value_y))
        color = "#059669" if value < 0 else "#dc2626" if value > 0 else "#6b7280"
        elements.append(
            f'<rect x="{center - bar_width / 2:.1f}" y="{bar_y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}" fill-opacity="0.82"/>'
        )
        label_y = value_y - 8 if value < 0 else value_y + 18
        elements.append(
            f'<text x="{center:.1f}" y="{label_y:.1f}" text-anchor="middle" class="label">{value:+.1f}</text>'
        )
        escaped = html.escape(category)
        elements.append(
            f'<text x="{center:.1f}" y="{height - 92}" transform="rotate(-28 {center:.1f} {height - 92})" text-anchor="end" class="label">{escaped}</text>'
        )
    elements.extend(
        [
            f'<text x="18" y="{top + plot_height / 2:.1f}" transform="rotate(-90 18 {top + plot_height / 2:.1f})" text-anchor="middle" class="label">paired median total latency: speculative − baseline (ms)</text>',
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 18}" text-anchor="middle" class="label">negative is faster; positive is slower</text>',
        ]
    )
    return _svg_document(
        "Total-latency crossover by prompt category",
        "Paired median total request latency difference by prompt category. Negative values favor speculative routing.",
        "\n".join(elements),
        width=width,
        height=height,
    )


def atomic_write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", dir=path.parent, text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _metric(summary: dict[str, object], field: str, percentile_name: str) -> float | None:
    value = summary.get(field)
    if isinstance(value, dict) and isinstance(value.get(percentile_name), (int, float)):
        return float(value[percentile_name])
    return None


def _fmt_ms(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f} ms"


def _fmt_float(value: float | None, suffix: str = "", digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def _markdown_value(value: object) -> str:
    if value is None:
        return "not used"
    if isinstance(value, (dict, list)):
        return f"`{json.dumps(value, sort_keys=True)}`"
    return str(value).replace("|", "\\|")


def _conclusion(analysis: dict[str, object]) -> tuple[str, str]:
    paired = analysis["paired"]
    assert isinstance(paired, dict)
    pairs = int(paired["pairs"])
    total_interval = paired["total_difference_median_bootstrap_95_ci"]
    first_output_interval = paired[
        "first_output_difference_median_bootstrap_95_ci"
    ]
    categories = analysis["categories"]
    assert isinstance(categories, list)
    category_directions = set()
    for category in categories:
        if isinstance(category, dict) and isinstance(
            category.get("paired_total_difference_ms"), dict
        ):
            difference = float(category["paired_total_difference_ms"]["p50"])
            category_directions.add(-1 if difference < 0 else 1 if difference > 0 else 0)
    if (
        pairs == 0
        or not isinstance(total_interval, tuple)
        or not isinstance(first_output_interval, tuple)
    ):
        return "inconclusive", "No complete successful baseline/speculative pairs were available."
    total_lower, total_upper = total_interval
    first_lower, first_upper = first_output_interval
    total_difference = paired.get("total_difference_ms")
    first_output_difference = paired.get("first_output_difference_ms")
    total_median = float(total_difference["p50"])
    first_output_median = float(first_output_difference["p50"])
    first_output_context = (
        f"The paired first-output median was {first_output_median:+.3f} ms "
        f"with a bootstrap 95% interval of [{first_lower:+.3f}, {first_upper:+.3f}] ms."
    )
    if -1 in category_directions and 1 in category_directions:
        return (
            "workload-dependent",
            f"Category-level paired total-latency medians crossed zero; the overall paired median was {total_median:+.1f} ms with a bootstrap 95% interval of [{total_lower:+.1f}, {total_upper:+.1f}] ms. {first_output_context}",
        )
    if total_upper < 0:
        return (
            "helped",
            f"The speculative route reduced paired median total latency by {-total_median:.1f} ms; bootstrap 95% interval [{total_lower:+.1f}, {total_upper:+.1f}] ms. {first_output_context}",
        )
    if total_lower > 0:
        return (
            "hurt",
            f"The speculative route increased paired median total latency by {total_median:.1f} ms; bootstrap 95% interval [{total_lower:+.1f}, {total_upper:+.1f}] ms. {first_output_context}",
        )
    return (
        "inconclusive",
        f"The paired total-latency median was {total_median:+.1f} ms and its bootstrap 95% interval crossed zero: [{total_lower:+.1f}, {total_upper:+.1f}] ms. {first_output_context}",
    )


def render_report(
    records: Sequence[Record],
    analysis: dict[str, object],
    manifest: dict[str, object],
    generated_charts: set[str],
) -> str:
    conclusion, conclusion_text = _conclusion(analysis)
    evidence_kind = str(manifest.get("evidence_kind", "unspecified"))
    modes = analysis["modes"]
    paired = analysis["paired"]
    categories = analysis["categories"]
    output_lengths = analysis["output_lengths"]
    assert isinstance(modes, list)
    assert isinstance(paired, dict)
    assert isinstance(categories, list)
    assert isinstance(output_lengths, list)
    lines = [
        "# SPECULATION_AUTOPSY_01",
        "",
        "Where speculative decoding helped, where it lost, and what the HTTP boundary can actually prove",
        "",
        "## 1. Executive result",
        "",
        f"**Conclusion: {conclusion}.** {conclusion_text}",
        "",
        f"Evidence classification from the manifest: `{evidence_kind}`. The analysis retained {analysis['records']} raw request records and formed {paired['pairs']} complete successful pairs; {analysis['excluded_pairs']} pairs were excluded from paired latency statistics because one or both requests failed or lacked the metric.",
        "",
        "The goal was not to manufacture the largest speedup screenshot. It was to identify the workload envelope in which speculative decoding earned its additional compute.",
        "",
        "## 2. Hypothesis",
        "",
        "At low concurrency, an engine-owned speculative configuration may reduce client-observed time to the first generated-output SSE delta and total latency for workloads with sufficient draft acceptance. Drafting, verification, model mismatch, short outputs, and serving overhead can instead make it neutral or slower.",
        "",
        "## 3. Architecture and responsibility boundary",
        "",
        "vLLM owns proposal, target-model verification, KV-cache operations, and acceptance. The Rust service selects an explicit baseline or speculative upstream, forwards bytes with backpressure, and records HTTP/SSE-boundary observations. Python validates the corpus, invokes the Rust measurement engine, and analyzes its raw records; it is not in the dataplane and contains no second SSE parser.",
        "",
        "## 4. What the first design got wrong",
        "",
        "An HTTP proxy cannot correctly perform token-level speculative decoding from OpenAI-compatible SSE text. That boundary exposes neither token IDs nor logits, probability distributions, KV-cache state, or batched verification primitives. Racing complete text streams would be a different algorithm and would not preserve the target distribution by construction. The corrected design keeps speculation inside the inference engine and treats the proxy as the controlled experiment and observability boundary.",
        "",
        "## 5. Hardware and software manifest",
        "",
    ]
    if manifest:
        lines.extend(["The complete machine-readable manifest is in [manifest.json](manifest.json).", ""])
        manifest_keys = (
            "target_model",
            "target_model_revision",
            "tokenizer_revision",
            "chat_template",
            "draft_model",
            "draft_model_revision",
            "vllm_version",
            "container_image",
            "gpu",
            "gpu_count",
            "driver",
            "cuda",
            "dtype",
            "quantization",
            "max_model_len",
        )
        lines.extend(["| Fact | Captured value |", "| --- | --- |"])
        for key in manifest_keys:
            if key in manifest:
                lines.append(f"| {key} | {_markdown_value(manifest[key])} |")
        lines.append("")
    else:
        lines.extend(
            [
                "No environment manifest was supplied to the analyzer. Results without that context are not publishable as a controlled real-engine comparison.",
                "",
            ]
        )

    lines.extend(["## 6. Experimental controls", ""])
    controls = {
        "sampling": manifest.get("sampling"),
        "speculative_config": manifest.get("speculative_config"),
        "warmup_requests": manifest.get("warmup_requests"),
        "measured_requests_per_prompt": manifest.get("measured_requests_per_prompt"),
        "request_concurrency": manifest.get("request_concurrency"),
        "seed": manifest.get("seed", analysis["record_seed"]),
        "hardware_assignment": manifest.get("hardware_assignment"),
    }
    lines.extend(["| Control | Value |", "| --- | --- |"])
    for key, value in controls.items():
        if value is not None:
            lines.append(f"| {key} | {_markdown_value(value)} |")
    lines.extend(
        [
            "",
            "Raw ordering metadata records the seeded corpus schedule and whether baseline or speculative ran first inside every adjacent pair.",
            "",
            "## 7. Prompt corpus and workload shape",
            "",
        ]
    )
    prompt_ids = {record.prompt_id for record in records}
    category_counts = Counter(record.category for record in records)
    requested_lengths = sorted(
        {record.requested_max_tokens for record in records if record.requested_max_tokens is not None}
    )
    lines.append(
        f"The run covered {len(prompt_ids)} unique prompts across {len(category_counts)} categories. Requested maximum output-token targets present in raw records: {', '.join(map(str, requested_lengths)) if requested_lengths else 'not recorded'}."
    )
    lines.extend(["", "| Category | Raw requests |", "| --- | ---: |"])
    for category, count in sorted(category_counts.items()):
        lines.append(f"| {category} | {count} |")

    lines.extend(
        [
            "",
            "## 8. Measurements and statistical method",
            "",
            "The primary streaming-boundary metric is **time from request start to the first non-empty generated-output SSE delta**. It is not token-level TTFT: the proxy never sees tokenizer tokens. TTFB is tracked separately because metadata-only events can arrive first. Total client-observed latency captures the decode-time effect that first-output latency cannot.",
            "",
            "p50 and p95 use nearest-rank percentiles. For both first-output and total latency, paired differences are `speculative − baseline`, so negative values favor speculation. Paired ratios are `baseline / speculative`, so values above 1 favor speculation. Bootstrap intervals resample complete pairs with replacement and use the recorded analysis seed.",
            "",
            "| Mode | Samples | Success | Failure | First output p50 | First output p95 | Total p50 | Total p95 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in modes:
        assert isinstance(mode, dict)
        lines.append(
            "| {mode} | {samples} | {successes} | {failures} | {first_p50} | {first_p95} | {total_p50} | {total_p95} |".format(
                mode=mode["mode"],
                samples=mode["samples"],
                successes=mode["successes"],
                failures=mode["failures"],
                first_p50=_fmt_ms(_metric(mode, "time_to_first_output_delta_ms", "p50")),
                first_p95=_fmt_ms(_metric(mode, "time_to_first_output_delta_ms", "p95")),
                total_p50=_fmt_ms(_metric(mode, "total_ms", "p50")),
                total_p95=_fmt_ms(_metric(mode, "total_ms", "p95")),
            )
        )
    first_difference = paired.get("first_output_difference_ms")
    first_ratio = paired.get("first_output_ratio")
    first_difference_ci = paired.get(
        "first_output_difference_median_bootstrap_95_ci"
    )
    first_ratio_ci = paired.get("first_output_ratio_median_bootstrap_95_ci")
    total_difference = paired.get("total_difference_ms")
    total_ratio = paired.get("total_ratio")
    total_difference_ci = paired.get("total_difference_median_bootstrap_95_ci")
    total_ratio_ci = paired.get("total_ratio_median_bootstrap_95_ci")
    lines.extend(
        [
            "",
            f"Complete pairs: **{paired['pairs']}**. First-output wins/losses: **{paired['first_output_wins']}/{paired['first_output_losses']}**; total-latency wins/losses: **{paired['total_wins']}/{paired['total_losses']}** (ties are not counted as either).",
            "",
            f"First output — paired median difference: **{_fmt_ms(float(first_difference['p50']) if isinstance(first_difference, dict) else None, 3)}**; median ratio: **{_fmt_float(float(first_ratio['p50']) if isinstance(first_ratio, dict) else None, 'x', 4)}**. Bootstrap 95% intervals: **{f'[{first_difference_ci[0]:+.3f}, {first_difference_ci[1]:+.3f}] ms' if isinstance(first_difference_ci, tuple) else 'unavailable'}** and **{f'[{first_ratio_ci[0]:.4f}, {first_ratio_ci[1]:.4f}]x' if isinstance(first_ratio_ci, tuple) else 'unavailable'}**.",
            "",
            f"Total latency — paired median difference: **{_fmt_ms(float(total_difference['p50']) if isinstance(total_difference, dict) else None)}**; median ratio: **{_fmt_float(float(total_ratio['p50']) if isinstance(total_ratio, dict) else None, 'x')}**. Bootstrap 95% intervals: **{f'[{total_difference_ci[0]:+.1f}, {total_difference_ci[1]:+.1f}] ms' if isinstance(total_difference_ci, tuple) else 'unavailable'}** and **{f'[{total_ratio_ci[0]:.2f}, {total_ratio_ci[1]:.2f}]x' if isinstance(total_ratio_ci, tuple) else 'unavailable'}** ({analysis['bootstrap_iterations']} resamples, analysis seed {analysis['bootstrap_seed']}).",
            "",
            f"Reported completion-token counts matched in **{paired['completion_token_count_matches']}/{paired['completion_token_count_comparisons']}** comparable pairs. Generated-output character counts matched in **{paired['output_char_count_matches']}/{paired['output_char_count_comparisons']}** comparable pairs. These length proxies are not an output-equivalence or distribution-equivalence test.",
            "",
            "| Category | Pairs | Baseline first-output p50 | Speculative first-output p50 | Paired first-output median difference | Paired total median difference | Paired total median ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for category in categories:
        assert isinstance(category, dict)
        baseline = category.get("baseline")
        speculative = category.get("speculative")
        category_first_difference = category.get(
            "paired_first_output_difference_ms"
        )
        category_total_difference = category.get("paired_total_difference_ms")
        category_total_ratio = category.get("paired_total_ratio")
        lines.append(
            f"| {category['category']} | {category['pairs']} | "
            f"{_fmt_ms(float(baseline['p50']) if isinstance(baseline, dict) else None)} | "
            f"{_fmt_ms(float(speculative['p50']) if isinstance(speculative, dict) else None)} | "
            f"{_fmt_ms(float(category_first_difference['p50']) if isinstance(category_first_difference, dict) else None, 3)} | "
            f"{_fmt_ms(float(category_total_difference['p50']) if isinstance(category_total_difference, dict) else None)} | "
            f"{_fmt_float(float(category_total_ratio['p50']) if isinstance(category_total_ratio, dict) else None, 'x')} |"
        )
    if output_lengths:
        lines.extend(
            [
                "",
                "Engine-reported completion lengths support the following descriptive groups. Output rate means reported completion tokens divided by total client-observed request seconds; it is not isolated decoder throughput.",
                "",
                "| Completion tokens | Mode | n | First output p50 | Total p50 | End-to-end output tokens/s p50 |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for group in output_lengths:
            assert isinstance(group, dict)
            first_output = group.get("first_output_ms")
            total = group.get("total_ms")
            rate = group.get("end_to_end_output_tokens_per_second")
            lines.append(
                f"| {group['output_tokens']} | {group['mode']} | {group['samples']} | "
                f"{_fmt_ms(float(first_output['p50']) if isinstance(first_output, dict) else None)} | "
                f"{_fmt_ms(float(total['p50']) if isinstance(total, dict) else None)} | "
                f"{_fmt_float(float(rate['p50']) if isinstance(rate, dict) else None)} |"
            )
    else:
        lines.extend(
            [
                "",
                "No successful record contained engine-reported `completion_tokens`, so output-length grouping, end-to-end output rate, and `latency-by-output-length.svg` were omitted.",
            ]
        )
    if "ttft-distribution.svg" in generated_charts:
        lines.extend(["", "![First generated-output delta distribution](ttft-distribution.svg)"])
    if "crossover.svg" in generated_charts:
        lines.extend(["", "![Workload crossover](crossover.svg)"])
    if "latency-by-output-length.svg" in generated_charts:
        lines.extend(["", "![Latency by output length](latency-by-output-length.svg)"])

    helped = []
    lost = []
    neutral = []
    for category in categories:
        if not isinstance(category, dict) or not isinstance(
            category.get("paired_total_difference_ms"), dict
        ):
            neutral.append(str(category.get("category")))
            continue
        total_value = float(category["paired_total_difference_ms"]["p50"])
        first_output = category.get("paired_first_output_difference_ms")
        first_value = (
            float(first_output["p50"]) if isinstance(first_output, dict) else None
        )
        entry = (
            f"`{category['category']}`: paired total-latency median {total_value:+.1f} ms; "
            f"first-output median {f'{first_value:+.3f} ms' if first_value is not None else '—'}"
        )
        if total_value < 0:
            helped.append(entry)
        elif total_value > 0:
            lost.append(entry)
        else:
            neutral.append(entry)
    lines.extend(["", "## 9. Where speculation helped", ""])
    lines.extend([f"- {entry}" for entry in helped] or ["No category had a negative paired median in the captured data."])
    lines.extend(
        [
            "",
            f"Across individual complete pairs, total latency improved in {paired['total_wins']} and regressed in {paired['total_losses']}; ties are omitted. These are descriptive workload slices, not universal model claims.",
        ]
    )
    lines.extend(["", "## 10. Where speculation lost", ""])
    lines.extend([f"- {entry}" for entry in lost] or ["No category had a positive paired median in the captured data."])
    if neutral:
        lines.extend(["", "Unavailable or exactly tied category summaries: " + ", ".join(neutral) + "."])

    lines.extend(
        [
            "",
            "## 11. Errors and excluded samples",
            "",
            "Failed observations remain in `raw-samples.jsonl`; they are counted here and excluded only from metrics that require a successful value or complete pair.",
            "",
            "| Mode | Status | Count |",
            "| --- | --- | ---: |",
        ]
    )
    error_rows = 0
    for mode in modes:
        assert isinstance(mode, dict)
        failures = mode.get("failure_counts")
        if isinstance(failures, dict):
            for status, count in failures.items():
                lines.append(f"| {mode['mode']} | {status} | {count} |")
                error_rows += 1
    if not error_rows:
        lines.append("| both | none observed | 0 |")
    lines.extend(["", f"Excluded pairs: **{analysis['excluded_pairs']}**."])

    lines.extend(["", "## 12. Engine telemetry", ""])
    telemetry = manifest.get("engine_telemetry")
    if isinstance(telemetry, dict):
        source = telemetry.get("source")
        if isinstance(source, str):
            lines.extend(
                [
                    f"The verbatim counter extract is in [{source}]({source}).",
                    "",
                ]
            )
        coverage = telemetry.get("coverage")
        if isinstance(coverage, str):
            lines.extend([f"Coverage: {coverage}.", ""])
        baseline_telemetry = telemetry.get("baseline")
        speculative_telemetry = telemetry.get("speculative")
        lines.extend(
            [
                "| Arm | Requests | Prompt tokens | Generation tokens | Engine e2e sum | Engine e2e mean |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm, values in (
            ("baseline", baseline_telemetry),
            ("speculative", speculative_telemetry),
        ):
            if not isinstance(values, dict):
                continue
            lines.append(
                f"| {arm} | {values.get('requests', '—')} | "
                f"{values.get('prompt_tokens', '—')} | "
                f"{values.get('generation_tokens', '—')} | "
                f"{_fmt_float(float(values['e2e_latency_seconds_sum']), ' s', 3) if isinstance(values.get('e2e_latency_seconds_sum'), (int, float)) else '—'} | "
                f"{_fmt_float(float(values['e2e_latency_seconds_mean']), ' s', 3) if isinstance(values.get('e2e_latency_seconds_mean'), (int, float)) else '—'} |"
            )
        if isinstance(speculative_telemetry, dict):
            accepted_ratio = speculative_telemetry.get("accepted_draft_token_ratio")
            lines.extend(
                [
                    "",
                    f"The speculative engine created **{speculative_telemetry.get('draft_tokens', '—')}** draft tokens across **{speculative_telemetry.get('drafts', '—')}** drafts and accepted **{speculative_telemetry.get('accepted_tokens', '—')}** draft tokens. The derived accepted-draft-token ratio was **{float(accepted_ratio) * 100:.2f}%**. Accepted tokens by draft position: `{speculative_telemetry.get('accepted_tokens_per_position', '—')}`.",
                ]
                if isinstance(accepted_ratio, (int, float))
                else []
            )
    else:
        lines.append(
            "No speculative acceptance-rate or accepted-draft-token telemetry was captured. The HTTP proxy cannot infer those engine-internal values from text streams."
        )

    lines.extend(["", "## 13. Limitations", ""])
    limitations = manifest.get("limitations")
    if isinstance(limitations, list):
        lines.extend(f"- {item}" for item in limitations)
    elif isinstance(limitations, str):
        lines.append(f"- {limitations}")
    lines.extend(
        [
            "- The measurements are client-observed and cannot establish token acceptance, output-distribution equivalence, GPU energy, or isolated engine decode time.",
            "- Concurrency-one results do not establish saturation throughput, queueing behavior, p99 latency, or production capacity.",
            "- Bootstrap intervals describe sampling uncertainty in the captured pairs; they do not remove hardware, thermal, model, or deployment confounding.",
        ]
    )
    usage_successes = sum(
        1 for record in successful_records(records) if record.completion_tokens is not None
    )
    total_successes = len(successful_records(records))
    lines.append(
        f"- Engine usage coverage was {usage_successes}/{total_successes} successful requests."
    )

    lines.extend(["", "## 14. Reproduction commands", ""])
    commands = manifest.get("commands")
    if isinstance(commands, dict):
        for name, command in commands.items():
            lines.extend([f"### {name}", "", "```bash", str(command), "```", ""])
    elif isinstance(commands, list):
        lines.extend(["```bash", *[str(command) for command in commands], "```", ""])
    else:
        lines.append("Exact launch and benchmark commands were not present in the supplied manifest.")

    lines.extend(
        [
            "",
            "## 15. Follow-up questions",
            "",
            "- Does the direction persist across a second run and a hardware-role crossover?",
            "- Which prompt or output features correlate with draft acceptance and verification efficiency?",
            "- How do latency and cost change across speculative-token counts and draft models?",
            "- What changes at realistic concurrency under a separately designed open-loop workload?",
            "- Do output-equivalence checks reveal any serving-configuration mismatch between arms?",
            "",
        ]
    )
    return "\n".join(lines)


def generate_artifacts(
    records: Sequence[Record],
    manifest: dict[str, object],
    output_dir: Path,
    *,
    report_path: Path | None = None,
    bootstrap_iterations: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    analysis = analyze(records, bootstrap_iterations=bootstrap_iterations, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_contents = {
        "ttft-distribution.svg": ttft_distribution_svg(records),
        "latency-by-output-length.svg": latency_by_output_length_svg(records),
        "crossover.svg": crossover_svg(analysis["categories"]),
    }
    generated = set()
    for name, contents in chart_contents.items():
        path = output_dir / name
        if contents is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write_text(path, contents)
            generated.add(name)
    report_path = report_path or output_dir / "report.md"
    atomic_write_text(
        report_path,
        render_report(records, analysis, manifest, generated),
    )
    return analysis


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paired statistics, a Markdown report, and supported SVG charts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/speculation-autopsy-01/raw-samples.jsonl"),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/speculation-autopsy-01")
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--bootstrap-iterations", type=positive_integer, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        records = load_records(args.input)
        manifest = load_manifest(args.manifest)
        generate_artifacts(
            records,
            manifest,
            args.output_dir,
            report_path=args.report,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"generated analysis in {args.output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
