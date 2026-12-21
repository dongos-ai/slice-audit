"""Minimum arbitrary-bit disclosures for one task with a fixed first-failure path.

The solver sees true counts offline. The recipient sees only selected hits and
misses. Every completion of the other bits must preserve the task's reports.
See docs/FIRST-BITS-PROOF.md for the integer grid and witness argument.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class _Path:
    cost: int = 0
    previous: "_Path | None" = None
    pair: tuple[int, int] = (0, 0)

    def add(self, hits, misses):
        return _Path(self.cost + hits + misses, self, (hits, misses))


def _accept(states, score, grid, ceiling, m, d):
    """Scan possible outgoing hurdles, maintaining minima over incoming ones."""
    incoming = {}
    for (q, witness), path in states.items():
        if q <= score:
            incoming.setdefault(q, []).append((witness, path))

    # For each outgoing witness maximum, store the best cost before paying
    # this model's misses. That last payment depends only on the new hurdle.
    best = {}

    def consider(witness, path, hits):
        cost = path.cost + hits
        if witness not in best or cost < best[witness][0]:
            best[witness] = cost, path, hits

    out = {}
    for hurdle in grid:
        if hurdle > ceiling:
            break
        # An incoming state stays eligible at all larger outgoing hurdles.
        for witness, path in incoming.get(hurdle, ()):
            consider(witness, path, hurdle)
            if score > witness:
                consider(score, path, score)
        if hurdle >= score - d:
            for witness, (_, path, hits) in best.items():
                out[hurdle, witness] = path.add(hits, m - hurdle)
    return out


def solve(n, counts, events):
    """Return (minimum cost, list of (revealed hits, revealed misses)).

    Model 0 is 'initial'. Each later event is 'ship' for an approval, or
    'clear', 'fail', 'skip' for a rejection whose first failed task comes
    after, at, or before this task, respectively. Only approvals and the
    initial model can witness future failures. All inputs are in offer order.
    """
    if type(n) is not int or n <= 0:
        raise ValueError("expected a positive integer task size")
    if (
        not isinstance(counts, (list, tuple)) or not counts
        or not isinstance(events, (list, tuple)) or len(events) != len(counts)
        or any(type(c) is not int or not 0 <= c <= n for c in counts)
        or events[0] != "initial"
        or any(e not in ("ship", "clear", "fail", "skip") for e in events[1:])
    ):
        raise ValueError("invalid counts or event sequence")
    d = 3 * n // 100
    m = n - d
    # Only lower and upper bounds of equal-hurdle runs can be necessary.
    # A clear can cap a previous hurdle even though it never becomes a record.
    grid = {0, m}
    limit = m
    ceilings = [m] * len(counts)
    for i in reversed(range(len(counts))):
        ceilings[i] = limit
        if events[i] in ("initial", "ship"):
            grid.add(max(0, counts[i] - d))
        if events[i] in ("ship", "clear"):
            limit = min(limit, counts[i])
            grid.add(limit)
    grid = sorted(grid)

    # State (q, w) stores the largest hit requirement for a future pass
    # and the most hits revealed by a designated failure witness.
    states = {(0, 0): _Path()}
    for i, (c, event) in enumerate(zip(counts, events, strict=True)):
        if event in ("initial", "ship"):
            states = _accept(states, c, grid, ceilings[i], m, d)
        elif event == "clear":
            states = {key: p.add(key[0], 0) for key, p in states.items() if key[0] <= c}
        elif event == "fail":
            states = {
                key: p.add(0, n + d + 1 - key[1])
                for key, p in states.items() if key[1] >= c + d + 1
            }
        else:
            states = {key: p.add(0, 0) for key, p in states.items()}
        if not states:
            raise ValueError("task reports contradict the census counts")

    path = min(states.values(), key=lambda p: p.cost)
    cost = path.cost
    pairs = []
    while path.previous is not None:
        pairs.append(path.pair)
        path = path.previous
    pairs.reverse()
    return cost, pairs
