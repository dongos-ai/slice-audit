"""Sample the fixed-prefix construction in docs/ANCHOR-MENU.md.

One repeatedly scored model, g groups of size s, b planned items, no residual.
This research example returns private orders for inspection. An actual selector
could see only past marks and verdicts. It does not implement an audit.

python -S scripts/anchor_draw.py --small --turns 5 --seed 7
python -S scripts/anchor_draw.py --limit --turns 8
"""

import argparse
from collections import Counter
from itertools import islice
from math import comb, factorial, prod
from random import Random, SystemRandom
from typing import NamedTuple

if __package__:
    from . import anchor_menu, anchor_price
else:
    import anchor_menu
    import anchor_price


class Draw(NamedTuple):
    mark: int
    order: tuple[int, ...]


def _weight(x, s):
    """Number of b-subsets with this sorted profile, including relabelings."""
    repeats = prod(factorial(k) for k in Counter(x).values())
    return factorial(len(x)) // repeats * prod(comb(s, k) for k in x)


def _active(x, turns):
    """Strictly positive certificate in anchor_menu.reduction, cleared of fractions."""
    g, m, h = len(x), x[0], x[-1]
    if g < 3 or m == x[1] or h == x[-2] or h - m < 3 or turns == 1:
        return False
    if turns is None:
        return True
    latest = max(j ** (turns - 1) * (g - j) for j in range(1, g))
    loss = (g - 1) ** turns - (sum(x) - g * m) + (h - 1 - m) * latest
    return (g - 2) * g ** (turns - 1) > loss


def _routes(x, s, turns):
    """Integer tickets for each menu source, or None for the original plan.

    The sampled profile x has weight n_x out of C(gs,b). Divide its mass
    into g*n_x tickets. A menu with source x and target y receives (g-1)w
    tickets here and w tickets when y was sampled, w=min(n_x, g*n_y).
    Together the two routes have probability w/C(gs,b). The subsequent
    mark is independent of which route paid for this menu.
    """
    g = len(x)
    n = _weight(x, s)
    tickets = []
    if _active(x, turns):
        y = (x[0] + 1, *x[1:-1], x[-1] - 1)
        tickets.append((x, (g - 1) * min(n, g * _weight(y, s))))
    if g >= 3 and x[0] > 0 and x[-1] < s:
        # Only one sorted predecessor is possible, even if the extrema tie.
        prev = (x[0] - 1, *x[1:-1], x[-1] + 1)
        if _active(prev, turns):
            tickets.append((prev, min(_weight(prev, s), g * n)))
    unused = g * n - sum(k for _, k in tickets)
    if unused < 0:
        raise ArithmeticError("overspent profile")
    if unused:
        tickets.append((None, unused))
    return tickets


def _choose(tickets, rng):
    ticket = rng.randrange(sum(k for _, k in tickets))
    for source, k in tickets:
        if ticket < k:
            return source
        ticket -= k
    raise ArithmeticError("invalid ticket")


def _word(x, s, rng):
    """Uniformly interleave labels separately inside and outside the prefix."""
    prefix = [j for j, k in enumerate(x) for _ in range(k)]
    suffix = [j for j, k in enumerate(x) for _ in range(s - k)]
    rng.shuffle(prefix)
    rng.shuffle(suffix)
    return prefix + suffix


def _orders(x, source, names, queues, rng):
    """Role i names physical group names[i]. Rewind every queue on every use."""
    s = len(queues[0])
    if source is None:
        # A uniform relabeling puts a uniform minimizer at role zero,
        # including when the sorted profile has several equal minima.
        original = _word(x, s, rng)
    else:
        rows = anchor_menu.menu(source)
    first = True
    while True:
        if source is None:
            role = 0 if first else rng.randrange(len(x))
            word = (role if j == 0 else 0 if j == role else j for j in original)
        else:
            role = rng.randrange(len(x))
            word = _word(rows[role], s, rng)
        cursors = [iter(q) for q in queues]
        yield Draw(names[role], tuple(next(cursors[names[j]]) for j in word))
        first = False


def draw(g=32, s=64, b=256, turns=None, *, seed=None):
    """Return an iterator of marked full permutations. Item i has label i // s.

    A positive turn count selects the menus certified for that horizon and
    yields exactly that many draws. None uses all eligible menus indefinitely.
    Use independent bounded draws for the ideal law. A supplied integer seed
    gives a reproducible pseudorandom example only.
    """
    return _sample(g, s, b, turns, seed)[1]


def _sample(g, s, b, turns, seed):
    """Return the private menu source for the demonstration alongside the iterator."""
    anchor_price._validate(g, s, b, 0, turns)
    if seed is not None and type(seed) is not int:
        raise ValueError("expected an integer demonstration seed")
    rng = SystemRandom() if seed is None else Random(seed)
    counts = Counter(i // s for i in rng.sample(range(g * s), b))
    x = tuple(sorted(counts[j] for j in range(g)))
    source = _choose(_routes(x, s, turns), rng)
    names = rng.sample(range(g), g)
    queues = [rng.sample(range(j * s, (j + 1) * s), s) for j in range(g)]
    orders = _orders(x, source, names, queues, rng)
    return source, orders if turns is None else islice(orders, turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="three groups of three, prefix four")
    parser.add_argument("--turns", type=int, default=8, help="number of prefixes to display")
    parser.add_argument("--limit", action="store_true", help="use the infinite-horizon menu")
    parser.add_argument("--seed", type=int, help="deterministic demonstration only")
    args = parser.parse_args()
    if args.turns < 1:
        parser.error("--turns must be positive")
    g, s, b = (3, 3, 4) if args.small else (32, 64, 256)
    horizon = None if args.limit else args.turns
    source, stream = _sample(g, s, b, horizon, args.seed)
    label = "infinite horizon" if args.limit else f"fixed horizon {horizon}"
    print(f"Illustration only, {label}. {g} groups of {s}, prefix {b}.")
    print("Private branch", "original plan" if source is None else "variable-minimum menu")
    print("Use   Report   Private minimum   New items   Paid so far")
    seen = set()
    for i, (mark, order) in enumerate(islice(stream, args.turns), 1):
        prefix = set(order[:b])
        n = sum(q // s == mark for q in prefix)
        new = len(prefix - seen)
        seen.update(prefix)
        print(f"{i:3} {mark:8} {n:17} {new:11} {len(seen):13}")


if __name__ == "__main__":
    main()
