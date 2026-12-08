#!/usr/bin/env python3
"""Walk-forward experiment for the 11-triangle red-ball representation.

The first 33 red balls are mapped to 11 consecutive triangles.  Every feature
for draw t is built only from draws before t.  Ten genetic-search generations
fit feature weights on an optimization slice; the weights are then frozen and
evaluated on a later holdout slice.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


FEATURES = [
    "mask_transition",
    "freq_10",
    "freq_30",
    "freq_100",
    "omission",
    "repeat",
    "neighbor",
    "group_heat",
    "vertex_heat",
]


def rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order.astype(float) / max(len(values) - 1, 1)


def masks_for_draw(row: np.ndarray) -> np.ndarray:
    masks = np.zeros(11, dtype=np.int16)
    for number in row:
        masks[(number - 1) // 3] |= 1 << ((number - 1) % 3)
    return masks


def feature_matrix(
    reds: np.ndarray,
    target_index: int,
    transition_window: int = 600,
    lookback: int | None = None,
) -> np.ndarray:
    history = reds[:target_index]
    if lookback is not None:
        history = history[-lookback:]
    if len(history) < 30:
        raise ValueError("at least 30 earlier draws are required")

    masks = np.array([masks_for_draw(row) for row in history], dtype=np.int16)
    current_masks = masks[-1]
    start = max(1, len(masks) - transition_window)
    trans_hits = np.ones((8, 3), dtype=float)
    trans_total = np.full((8, 3), 2.0, dtype=float)
    for i in range(start, len(masks)):
        previous, following = masks[i - 1], masks[i]
        for group in range(11):
            state = int(previous[group])
            for vertex in range(3):
                trans_total[state, vertex] += 1
                trans_hits[state, vertex] += bool(following[group] & (1 << vertex))

    recent = {}
    for window in (10, 30, 100):
        actual_window = min(window, len(history))
        counts = np.bincount(history[-actual_window:].ravel(), minlength=34)[1:34].astype(float)
        recent[window] = counts / actual_window

    omissions = np.zeros(33, dtype=float)
    for number in range(1, 34):
        seen = np.flatnonzero(np.any(history == number, axis=1))
        omissions[number - 1] = len(history) - 1 - seen[-1] if len(seen) else len(history)

    last = set(int(n) for n in history[-1])
    repeat = np.array([float(number in last) for number in range(1, 34)])
    neighbor = np.array([
        float((number - 1 in last) or (number + 1 in last)) for number in range(1, 34)
    ])
    group_counts = np.zeros(11, dtype=float)
    vertex_counts = np.zeros(3, dtype=float)
    for row in history[-30:]:
        for number in row:
            group_counts[(number - 1) // 3] += 1
            vertex_counts[(number - 1) % 3] += 1

    rows = []
    for number in range(1, 34):
        group = (number - 1) // 3
        vertex = (number - 1) % 3
        rows.append([
            trans_hits[int(current_masks[group]), vertex] / trans_total[int(current_masks[group]), vertex],
            recent[10][number - 1],
            recent[30][number - 1],
            recent[100][number - 1],
            omissions[number - 1],
            repeat[number - 1],
            neighbor[number - 1],
            group_counts[group] / 30,
            vertex_counts[vertex] / 30,
        ])
    matrix = np.asarray(rows, dtype=float)
    return np.column_stack([rank01(matrix[:, col]) for col in range(matrix.shape[1])])


def prepare_examples(
    reds: np.ndarray,
    indices: range,
    lookback: int | None = None,
) -> list[tuple[np.ndarray, set[int]]]:
    return [
        (feature_matrix(reds, index, lookback=lookback), set(int(n) for n in reds[index]))
        for index in indices
    ]


def score_weights(weights: np.ndarray, examples: list[tuple[np.ndarray, set[int]]]) -> dict[str, float]:
    hits6, hits12 = [], []
    for matrix, actual in examples:
        scores = matrix @ weights
        ranked = np.argsort(-scores, kind="stable") + 1
        hits6.append(len(set(ranked[:6]) & actual))
        hits12.append(len(set(ranked[:12]) & actual))
    a6 = np.asarray(hits6)
    return {
        "avg_top6": float(a6.mean()),
        "avg_top12": float(np.mean(hits12)),
        "rate_2plus": float(np.mean(a6 >= 2)),
        "rate_3plus": float(np.mean(a6 >= 3)),
        "fitness": float(a6.mean() + 0.12 * np.mean(hits12) + 0.15 * np.mean(a6 >= 2) + 0.25 * np.mean(a6 >= 3)),
    }


def optimize(examples: list[tuple[np.ndarray, set[int]]], generations: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    population = [rng.dirichlet(np.ones(len(FEATURES))) for _ in range(36)]
    population[0] = np.repeat(1 / len(FEATURES), len(FEATURES))
    history = []
    for generation in range(1, generations + 1):
        ranked = sorted(((score_weights(w, examples)["fitness"], w) for w in population), reverse=True, key=lambda x: x[0])
        best_metrics = score_weights(ranked[0][1], examples)
        history.append({"generation": generation, **best_metrics})
        elites = [item[1] for item in ranked[:8]]
        next_population = elites.copy()
        while len(next_population) < 36:
            left, right = rng.choice(len(elites), size=2, replace=False)
            mix = rng.uniform(0.2, 0.8)
            child = mix * elites[left] + (1 - mix) * elites[right]
            child += rng.normal(0, 0.04, size=len(FEATURES))
            child = np.clip(child, 0.001, None)
            child /= child.sum()
            next_population.append(child)
        population = next_population
    winner = max(population, key=lambda w: score_weights(w, examples)["fitness"])
    return winner, history


def evaluate_details(weights: np.ndarray, examples, periods, reds) -> tuple[dict, list[dict]]:
    details = []
    for (matrix, actual), period, actual_row in zip(examples, periods, reds):
        scores = matrix @ weights
        ranked = np.argsort(-scores, kind="stable") + 1
        top6, top12 = ranked[:6], ranked[:12]
        details.append({
            "period": int(period),
            "prediction_top6": sorted(int(n) for n in top6),
            "candidate_top12": sorted(int(n) for n in top12),
            "actual": sorted(int(n) for n in actual_row),
            "top6_hits": len(set(top6) & actual),
            "top12_hits": len(set(top12) & actual),
        })
    metrics = score_weights(weights, examples)
    observed_total = sum(item["top6_hits"] for item in details)
    n = len(details)
    random_mean = n * 36 / 33
    single_variance = 6 * (6 / 33) * (1 - 6 / 33) * ((33 - 6) / 32)
    metrics.update({
        "periods": n,
        "total_top6_hits": observed_total,
        "random_avg_top6": 36 / 33,
        "random_avg_top12": 72 / 33,
        "top6_hit_z": (observed_total - random_mean) / math.sqrt(n * single_variance),
        "random_rate_2plus": float(hypergeom.sf(1, 33, 6, 6)),
        "random_rate_3plus": float(hypergeom.sf(2, 33, 6, 6)),
    })
    return metrics, details


def frequency_baseline(reds: np.ndarray, indices: range) -> dict[str, float]:
    hits6, hits12 = [], []
    for index in indices:
        counts = np.bincount(reds[index - 50:index].ravel(), minlength=34)[1:34]
        ranked = np.argsort(-counts, kind="stable") + 1
        actual = set(int(n) for n in reds[index])
        hits6.append(len(set(ranked[:6]) & actual))
        hits12.append(len(set(ranked[:12]) & actual))
    values = np.asarray(hits6)
    return {
        "avg_top6": float(values.mean()),
        "avg_top12": float(np.mean(hits12)),
        "rate_2plus": float(np.mean(values >= 2)),
        "rate_3plus": float(np.mean(values >= 3)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="lottery_data.csv")
    parser.add_argument("--opt-periods", type=int, default=180)
    parser.add_argument("--test-periods", type=int, default=60)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", default="output/triangle_graph_backtest.json")
    args = parser.parse_args()

    frame = pd.read_csv(args.data).sort_values("period").reset_index(drop=True)
    red_cols = [f"red{i}" for i in range(1, 7)]
    reds = frame[red_cols].astype(int).to_numpy()
    split = len(frame) - args.test_periods
    opt_start = split - args.opt_periods
    if opt_start < 120:
        raise SystemExit("not enough history")

    opt_indices = range(opt_start, split)
    test_indices = range(split, len(frame))
    print(f"building {args.opt_periods} optimization examples...")
    opt_examples = prepare_examples(reds, opt_indices)
    weights, generations = optimize(opt_examples, args.generations, args.seed)
    print(f"building {args.test_periods} holdout examples...")
    test_examples = prepare_examples(reds, test_indices)
    periods = frame.iloc[split:]["period"].astype(int).to_numpy()
    holdout, details = evaluate_details(weights, test_examples, periods, reds[split:])
    result = {
        "method": "11-triangle local-state model",
        "leakage_control": "weights fitted before holdout; every draw uses only earlier draws",
        "optimization_periods": [int(frame.iloc[opt_start].period), int(frame.iloc[split - 1].period)],
        "holdout_periods": [int(periods[0]), int(periods[-1])],
        "features": FEATURES,
        "weights": {name: float(value) for name, value in zip(FEATURES, weights)},
        "generations": generations,
        "optimization_metrics": score_weights(weights, opt_examples),
        "holdout_metrics": holdout,
        "frequency_baseline": frequency_baseline(reds, test_indices),
        "recent_10": details[-10:],
        "all_holdout": details,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "optimization_periods", "holdout_periods", "weights", "generations",
        "optimization_metrics", "holdout_metrics", "frequency_baseline", "recent_10"
    )}, ensure_ascii=False, indent=2))
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
