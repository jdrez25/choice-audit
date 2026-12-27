"""How much does each disputed profile move the fitted coefficients?"""

import argparse
import csv
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from logit import fit

TERMS = ("price50", "price100", "same_race", "in_person", "similar_age",
         "within20", "same_gender", "minutes30", "minutes45")

# Differences between the suggested design and the final regression table.
# A disputed profile changes as a unit, never one field at a time.
SUGGESTED = {
    4: {"minutes": "30"},
    12: {"age": "similar", "minutes": "30"},
    13: {"price": "150", "in_person": "0", "minutes": "45"},
    14: {"in_person": "1"},
}


def encode(row):
    levels = {"price": ("50", "100", "150"), "age": ("similar", "within20", "within40"),
              "minutes": ("30", "45", "60"), "same_race": ("0", "1"),
              "in_person": ("0", "1"), "same_gender": ("0", "1")}
    for field, allowed in levels.items():
        if row[field] not in allowed:
            raise ValueError(f"invalid {field} in profile {row['id']}")
    return (row["price"] == "50", row["price"] == "100", int(row["same_race"]),
            int(row["in_person"]), row["age"] == "similar", row["age"] == "within20",
            int(row["same_gender"]), row["minutes"] == "30", row["minutes"] == "45")


def load(path=Path(__file__).with_name("profiles.csv")):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {"id", "choices", "price", "same_race", "in_person", "age", "same_gender", "minutes"}
        header = reader.fieldnames or []
        if len(header) != len(fields) or set(header) != fields:
            raise ValueError("expected one column per profile field")
        rows = list(reader)
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("wrong number of fields in profile row")
        encode(row)
    if [int(r["id"]) for r in rows] != list(range(1, 17)):
        raise ValueError("expected profile IDs 1 through 16 in set order")
    values = [int(r["choices"]) for r in rows]
    if any(not 0 <= value <= 20 for value in values):
        raise ValueError("each profile must have 0 to 20 choices")
    counts = np.array(values).reshape(4, 4)
    if (counts.sum(axis=1) != 20).any():
        raise ValueError("expected 20 choices per set")
    return rows, counts


def design(rows, changed):
    changed = frozenset(changed)
    if not changed <= SUGGESTED.keys():
        raise ValueError("unknown profile substitution")
    matrix = []
    for i, row in enumerate(rows, 1):
        if i in changed:
            row = row | SUGGESTED[i]
        matrix.append(encode(row))
    return np.array(matrix, dtype=float).reshape(4, 4, len(TERMS))


def variants(rows, counts, penalty=1.0):
    estimates = {}
    for n in range(len(SUGGESTED) + 1):
        for subset in combinations(SUGGESTED, n):
            key = frozenset(subset)
            estimates[key] = fit(design(rows, key), counts, penalty)
    return estimates


def contributions(estimates):
    """Average each change over every order of switching from final to suggested."""
    n = len(SUGGESTED)
    return {
        profile: sum(
            (estimates[subset | {profile}] - beta) / (n * comb(n - 1, len(subset)))
            for subset, beta in estimates.items() if profile not in subset
        )
        for profile in SUGGESTED
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--penalty", type=float, default=1.0,
                        help="positive L2 penalty on summed loss (default 1)")
    args = parser.parse_args()
    try:
        estimates = variants(*load(), penalty=args.penalty)
    except (ValueError, ArithmeticError) as e:
        parser.error(str(e))
    changes = contributions(estimates)
    all_fits = np.array(list(estimates.values()))
    final = estimates[frozenset()]
    suggested = estimates[frozenset(SUGGESTED)]
    written = estimates[frozenset({12})]
    columns = [final, suggested, written, all_fits.min(0), all_fits.max(0), *changes.values()]
    labels = ["final", "suggest", "written", "min", "max", *(f"#{p}" for p in changes)]
    print(f"Penalty = {args.penalty:g}    Fits = {len(estimates)}")
    print(f"{'term':12}" + "".join(f"{name:>9}" for name in labels))
    for name, values in zip(TERMS, zip(*columns)):
        print(f"{name:12}" + "".join(f"{v:+9.4f}" for v in values))


if __name__ == "__main__":
    main()
