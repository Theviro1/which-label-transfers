"""Verify the matching design and selected aggregate results in Which Label Transfers?

The CSVs supply world-level counts and rounded contrasts. Other counts below
come from the indicated appendices. This script checks internal consistency
without training a model or accessing individual predictions.
"""

from csv import DictReader
from itertools import product
from math import comb, isclose
from pathlib import Path
from statistics import mean

from transfer import NAMES, OBSERVATIONS, cue_grid, sources

RESULTS = Path(__file__).resolve().parent / "results"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as src:
        return list(DictReader(src))


def worlds(filename, first):
    rows = read_csv(filename)
    ids = sorted(int(r["world"]) for r in rows)
    check(ids == list(range(first, first + 16)), f"Unexpected world IDs in {filename}")
    return rows


def adjusted_tails(wins):
    """Exact one-sided win tests for 16 worlds. Ties count as non-wins."""
    raw = [sum(comb(16, i) for i in range(w, 17)) / 2**16 for w in wins]
    adjusted = [0.0] * len(raw)
    peak = 0.0
    for rank, i in enumerate(sorted(range(len(raw)), key=raw.__getitem__)):
        peak = max(peak, (len(raw) - rank) * raw[i])
        adjusted[i] = min(peak, 1.0)
    return adjusted


def cycles():
    own, shift = range(4), (1, 2, 3, 0)
    check(sources(shift, own) == (3, 0, 1, 2), "Learning shift")
    check(sources(own, shift) == shift, "Test shift")
    # Appendix B. Each row gives own hits, shifted predecessor, shifted successor.
    learning = (1594, 1611, 17)
    test = (1858, 3, 1891)
    own_hits = learning[0] + test[0]
    matches = own_hits + learning[1] + test[2]
    always_next = own_hits + learning[2] + test[2]
    always_previous = own_hits + learning[1] + test[1]
    check((matches, always_next, always_previous) == (6954, 5360, 5066), "Cycle totals")
    print(f"Four-item cycles: {matches}/8192 matches vs {max(always_next, always_previous)} "
          "for the better fixed direction")


def check_maps(f, g):
    # Appendix F. Compose the inverse learning map with the query map.
    ids = list(range(16))
    check(sorted(f) == sorted(g) == ids, "Invalid permutation")
    fi, gi = [f.index(i) for i in ids], [g.index(i) for i in ids]
    grid = cue_grid(f, g)
    for i in ids:
        target = fi[g[i]]
        check(grid[i] == (i, g[i], fi[i], target), "Wrong composition order")
        rivals = [i, f[i], fi[i], g[i], gi[i]]
        for a, b in product((f, fi), (g, gi)):
            rivals.append(b[a[i]])
            if (a, b) != (fi, g):
                rivals.append(a[b[i]])
        check(len({i, g[i], fi[i], target}) == 4, "Aliased cue conditions")
        check(len(rivals) == 12 and target not in rivals, "Indistinguishable rival")


def crossed():
    p, q = OBSERVATIONS, NAMES
    check_maps(p, q)
    check_maps(q, p)
    forward, reverse = sources(p, q), sources(q, p)
    check(all(reverse[forward[i]] == i for i in range(len(p))), "Exchange symmetry")
    rows = worlds("crossed_worlds.csv", 773101)
    cues = read_csv("cues.csv")
    check(len(cues) == 8, "Missing cue combination")
    wins = []
    # Each rival count is the published maximum over 12 rules for one world.
    for role, n, expected in [("X", 64, (820, 30)), ("A", 512, (5571, 302))]:
        hits = [int(r[role + "_match"]) for r in rows]
        rival = [int(r[role + "_rival"]) for r in rows]
        check((sum(hits), sum(rival)) == expected, f"{role} totals")
        check(all(min(a, b) >= 0 and a + b <= n for a, b in zip(hits, rival)), "Counts")
        cells = {(s["learn_cue"], s["test_cue"]): s for s in cues if s["teach"] == role}
        check(set(cells) == set(product(("own", "shift"), repeat=2)), "Cue grid")
        check(all(int(c["queries"]) == 16*n for c in cells.values()), "Cue sample sizes")
        both = cells["shift", "shift"]
        check(int(both["rule_matches"]) == sum(hits), "Double shift")
        check(int(both["correct"]) == {"X": 7, "A": 126}[role], "True labels")
        total = sum(int(c["rule_matches"]) for c in cells.values())
        check(total == {"X": 3233, "A": 22039}[role], "Four-cue totals")
        wins.append(sum(a > b for a, b in zip(hits, rival)))
        print(f"Teach {role}: {sum(hits)}/{16*n} directed errors, {sum(rival)} rival "
              f"matches, {wins[-1]}/16 wins")
    adjusted = adjusted_tails(wins)
    check(adjusted == [2/65536, 2/65536], "Crossed tests")
    print("Crossed Holm p:", *(f"{p:.6g}" for p in adjusted))


def forecast():
    # Appendix G. Tolerances allow rounding of both the CSV and the paper.
    rows = worlds("forecast_worlds.csv", 774101)
    columns = [
        ("base_minus_full_brier", 0.05872, 0.00001),
        ("head_minus_full_brier", 0.00679, 0.00001),
        ("allocation_gain_pp", 1.624, 0.0055),
    ]
    scores = {r["forecast"]: r for r in read_csv("forecasts.csv")}
    check(set(scores) == {"P0", "G", "S", "H", "D"}, "Forecast rows")
    for model, (key, _, _) in zip(("P0", "H"), columns):
        gap = float(scores[model]["brier"]) - float(scores["D"]["brier"])
        check(isclose(gap, mean(float(r[key]) for r in rows), abs_tol=0.000015), key)
    wins = []
    for key, reported, tolerance in columns:
        values = [float(r[key]) for r in rows]
        check(isclose(mean(values), reported, abs_tol=tolerance), f"{key} mean")
        wins.append(sum(x > 0 for x in values))
        print(f"{key}: mean {mean(values):.6f} from rounded data, {wins[-1]}/16 wins")
    adjusted = adjusted_tails(wins)
    check(adjusted == [3/65536, 34/65536, 2517/65536], "Forecast tests")
    print("Forecast Holm p:", *(f"{p:.6g}" for p in adjusted))

    # Confusion matrices (TP, TN, FP, FN). Give each teaching direction equal weight.
    matrices = [(2840, 441, 527, 288), (17990, 8146, 3297, 3335)]
    check([sum(m) for m in matrices] == [4096, 32768], "Forecast sample sizes")
    agreement = mean((m[0] + m[3]) / sum(m) for m in matrices)
    accuracy = mean((m[0] + m[1]) / sum(m) for m in matrices)
    check(round(agreement, 4) == .7072 and round(accuracy, 4) == .7993, "D6 rates")
    print(f"Rule agreement {agreement:.2%}, forecast accuracy {accuracy:.2%}")

    # Fixed queries, raw view counts. Columns are both, first only, third only, neither.
    own, shift = (1411, 202, 163, 528), (1052, 115, 159, 402)
    changed = sum(own[1:3]) + sum(shift[1:3])
    check((changed, sum(own + shift)) == (639, 4032), "Partial reassignment")
    print(f"Changed matches after reassignment: {changed}/{sum(own + shift)}")


def conflicting_targets():
    # Appendix H. Four development worlds. Rows vary the field and code targets.
    # Columns count self, field alternative, code alternative and other choices.
    rows = [(150, 2, 4, 100), (148, 3, 2, 103), (6, 4, 155, 91), (4, 6, 149, 97)]
    check(all(sum(row) == 256 for row in rows), "Conflict totals")
    check([rows[j+2][2] - rows[j][2] for j in (0, 1)] == [151, 147], "Code effect")
    check([rows[j+1][1] - rows[j][1] for j in (0, 2)] == [1, 2], "Field effect")
    _, field, code, _ = rows[-1]
    print(f"Both targets redirected: {code}/256 followed the code, {field}/256 the fields")


if __name__ == "__main__":
    cycles()
    crossed()
    forecast()
    conflicting_targets()
    print("Design and aggregate checks passed.")
