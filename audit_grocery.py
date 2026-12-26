"""Read-only audit of ReChorus sequential ranking splits (TSV)."""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "dev", "test")
KEY = ("user_id", "item_id", "time")


def read_split(path, split):
    required = set(KEY)
    if split != "train":
        required.add("neg_items")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            try:
                user, item, time = (int(row[column]) for column in KEY)
                if None in row or None in row.values() or min(user, item) <= 0:
                    raise ValueError("invalid field count or nonpositive ID")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
            yield user, item, time, row.get("neg_items")


def audit(directory):
    histories = defaultdict(list)
    clicks = defaultdict(set)
    train_clicks = defaultdict(set)
    items = set()
    keys = Counter()
    stats = {}
    evaluations = {}
    for phase, split in enumerate(SPLITS):
        rows = list(read_split(directory / f"{split}.csv", split))
        if not rows:
            raise ValueError(f"{split}.csv is empty")
        stats[split] = {
            "rows": len(rows),
            "users": len({row[0] for row in rows}),
            "items": len({row[1] for row in rows}),
            "min_time": min(row[2] for row in rows),
            "max_time": max(row[2] for row in rows),
        }
        if split != "train":
            evaluations[split] = rows
        for user, item, time, _ in rows:
            histories[user].append((time, phase))
            clicks[user].add(item)
            if split == "train":
                train_clicks[user].add(item)
            items.add(item)
            keys[user, item, time] += 1

    issues = Counter(duplicate_interaction_keys=sum(n > 1 for n in keys.values()))
    visibility = {split: Counter() for split in SPLITS}
    for history in histories.values():
        # SeqReader concatenates splits in train/dev/test order before sorting.
        # Within-split ties do not affect these phase-level counts.
        history.sort()
        seen = Counter()
        for position, (time, phase) in enumerate(history):
            counts = visibility[SPLITS[phase]]
            counts["zero_history_rows"] += position == 0
            counts["total_prefix_length"] += position
            for source_phase, source in enumerate(SPLITS):
                counts[f"rows_with_{source}_in_prefix"] += seen[source_phase] > 0
            if any(seen[later] for later in range(phase + 1, len(SPLITS))):
                issues[f"{SPLITS[phase]}_rows_with_later_split_in_prefix"] += 1
            seen[phase] += 1
        phases_by_time = defaultdict(set)
        for time, phase in history:
            phases_by_time[time].add(phase)
        issues["cross_split_user_timestamp_groups"] += sum(
            len(phases) > 1 for phases in phases_by_time.values()
        )

    max_item = max(items)
    issues["train_users_without_sampleable_negatives"] = sum(
        len(positives) == max_item for positives in train_clicks.values()
    )
    candidate_results = {}
    for split, rows in evaluations.items():
        lengths = Counter()
        counts = Counter()
        for user, positive, _, raw in rows:
            try:
                negatives = ast.literal_eval(raw)
            except (SyntaxError, ValueError):
                negatives = None
            if not isinstance(negatives, list) or any(type(i) is not int for i in negatives):
                counts["malformed_rows"] += 1
                continue
            unique = set(negatives)
            lengths[len(negatives)] += 1
            counts["empty_rows"] += not negatives
            counts["duplicate_negative_rows"] += len(unique) != len(negatives)
            counts["positive_in_negatives_rows"] += positive in unique
            counts["out_of_range_rows"] += any(i < 1 or i > max_item for i in unique)
            counts["rows_with_unobserved_item_ids"] += bool(unique - items)
            counts["rows_with_other_known_positives"] += bool((unique & clicks[user]) - {positive})
        candidate_results[split] = {"negative_count_histogram": dict(sorted(lengths.items())), **counts}
        for name in ("malformed_rows", "empty_rows", "duplicate_negative_rows",
                     "positive_in_negatives_rows", "out_of_range_rows"):
            issues[f"{split}_{name}"] = counts[name]
        issues[f"{split}_inconsistent_negative_counts"] = len(lengths) > 1

    for split, counts in visibility.items():
        eligible = stats[split]["rows"] - counts["zero_history_rows"]
        stats[split].update(counts)
        stats[split]["eligible_rows_before_reader_merge"] = eligible
        stats[split]["mean_uncapped_history_length"] = (
            counts["total_prefix_length"] / eligible if eligible else None
        )
        issues[f"{split}_no_eligible_rows"] = eligible == 0

    return {
        "data_dir": str(directory.resolve()),
        "users": len(histories),
        "items": len(items),
        "max_item_id": max_item,
        "splits": stats,
        "candidates": candidate_results,
        "issues": dict(issues),
        "status": "REVIEW" if any(issues.values()) else "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.data_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(json.dumps(result, indent=2))
    return int(result["status"] == "REVIEW")


if __name__ == "__main__":
    raise SystemExit(main())
