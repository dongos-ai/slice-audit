"""Exact finite-population witness for two audits with a shared order.

The first comparison always clears two perfect models on the same depth.
After that verdict, an observer encodes the sampled set into one chosen
integer. The next model is fixed from that message before its audit starts.
Run with Python 3.10+ and no site packages.
"""

from fractions import Fraction
from itertools import combinations
from math import comb, floor
from operator import index

N, BATCH, DEN, SCALE = 2048, 64, 80, 1 << 40
K = 3 * N // 100 + 1


def zero_path():
    """Compute the first crossing from the stake definition on ties alone.

    The blocking boundary 1-K is negative, hence its stake is always zero.
    On every tested batch at least K unseen items remain, so neither count
    rule decides. Floor the wealth after each draw, even within a batch.
    """
    wealth = SCALE
    trace = []
    for end in range(BATCH, N - K + 1, BATCH):
        t = end - BATCH
        u, q = Fraction(K, N - t), Fraction(4, t + 32)
        stake = min(230, floor(256 * u * (1 - u) / (q + u**2)))
        for seen in range(t, end):
            wealth = floor(wealth * (1 + Fraction(stake * K, 256 * (N - seen - K))))
        trace.append((end, stake, wealth))
        if wealth >= DEN * SCALE:
            return trace
    raise ArithmeticError("no wealth crossing before a deterministic decision")


def gap_tail(n, sampled, length):
    """Exact probability of a cyclic gap of at least length unsampled IDs.

    Mark a uniformly random member of a uniform sampled subset. Each rooted
    subset has equal probability. Its marked ID and clockwise gap counts
    uniquely determine it, including when the pattern has rotational symmetry.
    Each weak composition of n-sampled into sampled gaps has n possible roots.
    For j specified gaps subtract length from each, then use stars and bars
    and inclusion-exclusion over the sampled gaps.
    """
    if not 1 <= sampled <= n or length < 1:
        raise ValueError("expected a nonempty sample and a positive gap length")
    terms = min(sampled, (n - sampled) // length)
    count = sum(
        (-1) ** (j - 1) * comb(sampled, j) * comb(n - 1 - length * j, sampled - 1)
        for j in range(1, terms + 1)
    )
    return Fraction(count, comb(n - 1, sampled - 1))


def longest_gap_start(observed, n=N):
    """Encode only the first ID of a longest gap. Smallest start wins ties."""
    ids = sorted(map(index, observed))
    if not ids or ids[0] < 0 or ids[-1] >= n or len(set(ids)) != len(ids):
        raise ValueError("expected distinct sampled IDs within the circle")
    pairs = zip(ids, ids[1:] + [ids[0] + n])
    # Minimize negative length first, then the unsigned start ID.
    return min((-(b - a - 1), (a + 1) % n) for a, b in pairs)[1]


def error_ids(message):
    """Decode one 11-bit integer. No access to sampled IDs or gap length."""
    if type(message) is not int or not 0 <= message < N:
        raise ValueError("expected an 11-bit integer")
    return frozenset((message + j) % N for j in range(K))


def menu_error_ids(message):
    """Two copies of 31 points on a modular line, indexed by seven bits."""
    if type(message) is not int or not 0 <= message < 128:
        raise ValueError("expected a 7-bit integer")
    a, b = divmod(message, 32)
    return frozenset(1024 * copy + 32 * x + (a * x + b) % 32 for copy in (0, 1) for x in range(31))


def menu_message(observed):
    """Send the first missed entry, or zero if every entry was touched."""
    seen = set(observed)
    return next((i for i in range(128) if seen.isdisjoint(menu_error_ids(i))), 0)


def menu_bounds(depth):
    """Bound just the all-zero route for a fixed 128-entry menu and any 64.

    Distinct slopes differ by ±1, ±2 or ±3. Equality has at most two
    solutions modulo 32 per copy. Parallel lines never meet. Verify the
    resulting lower bound of 120 on pairwise union size by enumeration.
    """
    menu = [menu_error_ids(i) for i in range(128)]
    smallest = min(len(a | b) for a, b in combinations(menu, 2))
    if smallest != 120 or any(len(entry) != K or max(entry) >= N for entry in menu):
        raise ArithmeticError("unexpected menu geometry")

    def miss(size):
        return Fraction(comb(N - size, depth), comb(N, depth))

    # Second Bonferroni bound for seven bits. The ordinary union bound for
    # six bits says nothing about false clearance on paths containing errors.
    return 128 * miss(K) - comb(128, 2) * miss(smallest), 64 * miss(K)


def main():
    trace = zero_path()
    for end, stake, wealth in trace:
        print(f"{end:3d} draws   stake {stake:3d}/256   wealth {wealth:,}")
    depth = trace[-1][0]
    shared = gap_tail(N, depth, K)
    fixed = Fraction(comb(N - K, depth), comb(N, depth))
    if depth != 256 or not fixed < Fraction(1, DEN) < Fraction(2, DEN) < shared:
        raise ArithmeticError("witness no longer exceeds the two-edge budget")
    print(f"Shared order with 11-bit message, false clearance at least {float(shared)!r}")
    print(f"Fresh order, probability of this all-zero path {float(fixed)!r}")
    print(f"Fixed two-edge error budget {float(Fraction(2, DEN))!r}")
    seven, six = menu_bounds(depth)
    if not six < Fraction(2, DEN) < seven:
        raise ArithmeticError("menu comparison failed")
    print(f"Seven-bit menu, false clearance at least {float(seven)!r}")
    print(f"Six-bit menu, all-zero false-clear path only, at most {float(six)!r}")


if __name__ == "__main__":
    main()
