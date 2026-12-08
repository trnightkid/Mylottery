#!/usr/bin/env python3
"""Choose a recent-history lookback for the 11-triangle model.

Window selection uses only the optimization slice.  The latest holdout slice is
reported after the winning window is fixed.  This keeps the latest results out
of the lookback decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triangle_graph_backtest import optimize, prepare_examples, score_weights


def block_volatility(weights, examples, block=20):
    means = []
    for start in range(0, len(examples), block):
        part = examples[start:start + block]
        if part:
            means.append(score_weights(weights, part)["avg_top6"])
    return float(np.std(means)), means


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="lottery_data.csv")
    parser.add_argument("--opt-periods", type=int, default=180)
    parser.add_argument("--test-periods", type=int, default=60)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--windows", default="30,40,50,60,80,100,120,160,240,360,600")
    parser.add_argument("--output", default="output/triangle_window_sweep.json")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    frame = pd.read_csv(args.data).sort_values("period").reset_index(drop=True)
    reds = frame[[f"red{i}" for i in range(1, 7)]].astype(int).to_numpy()
    split = len(frame) - args.test_periods
    opt_start = split - args.opt_periods
    opt_indices = range(opt_start, split)
    test_indices = range(split, len(frame))
    windows = [int(value) for value in args.windows.split(",")]

    rows = []
    models = {}
    for window in windows:
        print(f"window={window}: build optimization examples")
        examples = prepare_examples(reds, opt_indices, lookback=window)
        weights, generations = optimize(examples, args.generations, args.seed + window)
        metrics = score_weights(weights, examples)
        volatility, blocks = block_volatility(weights, examples)
        # Reward hits while penalizing a window whose performance is concentrated
        # in only one short regime.
        stable_score = metrics["avg_top6"] - 0.35 * volatility
        row = {
            "window": window,
            **metrics,
            "block_top6": blocks,
            "block_volatility": volatility,
            "stable_score": stable_score,
            "weights": weights.tolist(),
            "generations": generations,
        }
        rows.append(row)
        models[window] = weights

    selected = max(rows, key=lambda item: item["stable_score"])
    selected_window = selected["window"]
    print(f"selected window={selected_window}; build untouched holdout")
    test_examples = prepare_examples(reds, test_indices, lookback=selected_window)
    test_metrics = score_weights(models[selected_window], test_examples)
    test_volatility, test_blocks = block_volatility(models[selected_window], test_examples, block=10)
    test_metrics.update({"block_top6": test_blocks, "block_volatility": test_volatility})

    # Diagnostic only: evaluate all windows on holdout after the selection.  This
    # table must not be used to claim that its hindsight winner is deployable.
    hindsight = []
    for row in rows:
        examples = prepare_examples(reds, test_indices, lookback=row["window"])
        metrics = score_weights(models[row["window"]], examples)
        volatility, blocks = block_volatility(models[row["window"]], examples, block=10)
        hindsight.append({
            "window": row["window"],
            **metrics,
            "block_top6": blocks,
            "block_volatility": volatility,
        })

    result = {
        "selection_rule": "max optimization avg_top6 minus 0.35 times 20-period block volatility",
        "optimization_periods": [int(frame.iloc[opt_start].period), int(frame.iloc[split - 1].period)],
        "holdout_periods": [int(frame.iloc[split].period), int(frame.iloc[-1].period)],
        "selected_window": selected_window,
        "selected_optimization": selected,
        "selected_holdout": test_metrics,
        "optimization_leaderboard": sorted(rows, key=lambda item: item["stable_score"], reverse=True),
        "holdout_diagnostic_not_for_selection": sorted(hindsight, key=lambda item: item["avg_top6"], reverse=True),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_window": selected_window,
        "selected_optimization": {key: selected[key] for key in (
            "avg_top6", "avg_top12", "rate_2plus", "rate_3plus", "block_top6",
            "block_volatility", "stable_score"
        )},
        "selected_holdout": test_metrics,
        "optimization_ranking": [
            {"window": item["window"], "avg_top6": item["avg_top6"],
             "volatility": item["block_volatility"], "stable_score": item["stable_score"]}
            for item in result["optimization_leaderboard"]
        ],
        "holdout_diagnostic": [
            {"window": item["window"], "avg_top6": item["avg_top6"],
             "avg_top12": item["avg_top12"], "volatility": item["block_volatility"]}
            for item in result["holdout_diagnostic_not_for_selection"]
        ],
    }, ensure_ascii=False, indent=2))
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
