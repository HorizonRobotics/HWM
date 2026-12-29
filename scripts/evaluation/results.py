# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from collections import defaultdict


class Results:
    def __init__(self, output, benchmark):
        self.output, self.benchmark = output, benchmark
        self.results = defaultdict(lambda: [0, 0])
        self.scores = []
        self.tasks = []

    def __enter__(self):
        self.stream = (self.output / "episodes.jsonl").open("x", encoding="utf-8", buffering=1)
        return self

    def append(self, result):
        print(json.dumps(result, allow_nan=False), file=self.stream)
        print(json.dumps(result, allow_nan=False), flush=True)
        counter = self.results[result.get("suite", "all")]
        counter[0] += int(result["success"])
        counter[1] += 1
        if "score" in result:
            self.scores.append(float(result["score"]))

    def __exit__(self, exc_type, *_):
        self.stream.close()
        summary = {
            "benchmark": self.benchmark,
            "complete": exc_type is None,
            "successes": sum(n for n, _ in self.results.values()),
            "episodes": sum(n for _, n in self.results.values()),
            "by_suite": {suite: {"successes": n, "episodes": total, "success_rate": n / total}
                         for suite, (n, total) in self.results.items()},
        }
        if summary["episodes"]:
            summary["success_rate"] = summary["successes"] / summary["episodes"]
        if self.tasks:
            summary["tasks"] = self.tasks
        if self.scores:
            summary["mean_episode_score"] = sum(self.scores) / len(self.scores)
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def merge_results(output, benchmark, shards):
    totals = {"benchmark": benchmark, "complete": True, "successes": 0, "episodes": 0}
    suites = defaultdict(lambda: [0, 0])
    scores = []
    ledger = None
    try:
        for directory in shards:
            part = json.loads((directory / "summary.json").read_text())
            n, k = part["episodes"], part["successes"]
            if part["benchmark"] != benchmark or part["complete"] is not True or not 0 <= k <= n:
                raise ValueError(f"Invalid shard summary: {directory}")
            totals["episodes"] += n
            totals["successes"] += k
            for key, row in part.get("by_suite", {}).items():
                suites[key][0] += row["successes"]
                suites[key][1] += row["episodes"]
            for row in part.get("tasks", []):
                row = dict(row)
                if "result" in row:
                    row["result"] = str(directory.relative_to(output) / row["result"])
                totals.setdefault("tasks", []).append(row)
            path = directory / "episodes.jsonl"
            if path.exists():
                if ledger is None:
                    ledger = (output / "episodes.jsonl").open("x")
                episodes = successes = 0
                with path.open() as stream:
                    for line in stream:
                        episode = json.loads(line)
                        episodes += 1
                        successes += int(episode["success"])
                        if "score" in episode:
                            scores.append(float(episode["score"]))
                        ledger.write(line)
                if (episodes, successes) != (n, k):
                    raise ValueError(f"Episode ledger disagrees with {directory}/summary.json")
    finally:
        if ledger:
            ledger.close()
    if not totals["episodes"]:
        raise ValueError("No episodes were evaluated")
    totals["success_rate"] = totals["successes"] / totals["episodes"]
    if suites:
        totals["by_suite"] = {key: dict(successes=k, episodes=n, success_rate=k/n) for key, (k, n) in suites.items() if n}
    if scores:
        totals["mean_episode_score"] = sum(scores) / len(scores)
    (output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    return totals
