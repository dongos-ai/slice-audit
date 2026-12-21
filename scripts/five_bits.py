"""Exact lower bound from the index of the least sampled stratum.

Run with python -S. All displayed probabilities come from counting subsets
and enumerating possible positions of one observed loss under a uniform order.
"""

from fractions import Fraction
from math import comb, floor
from operator import index

GROUPS, WIDTH = 32, 64
N, DEPTH, BATCH = GROUPS * WIDTH, 256, 64
K, SCALE, DEN = 3 * N // 100 + 1, 1 << 40, 80


def least_sampled(ids, groups=GROUPS, width=WIDTH):
    """Send one index, breaking count ties by smallest index."""
    counts = [0] * groups
    seen = set()
    for item in ids:
        i = index(item)
        if not 0 <= i < groups * width or i in seen:
            raise ValueError("expected distinct in-range IDs")
        counts[i // width] += 1
        seen.add(i)
    return counts.index(min(counts))


def error_ids(message):
    """A fixed menu. The receiver never learns a count, position or sampled ID."""
    if type(message) is not int or not 0 <= message < GROUPS:
        raise ValueError("expected a five-bit index")
    return frozenset(range(WIDTH * message, WIDTH * message + K))


def minimum_tail(groups, width, draws, minimum):
    """Probability every stratum contains at least minimum sampled items.

    After each stratum, dp[i] counts subsets of size i in the processed
    strata. Discard powers above draws, since later factors only add items.
    """
    if min(groups, width) < 1 or not 0 <= draws <= groups * width or minimum < 0:
        raise ValueError("invalid sample dimensions")
    if minimum == 0:
        return Fraction(1)
    if groups * minimum > draws:
        return Fraction(0)
    choices = [(j, comb(width, j)) for j in range(minimum, min(width, draws) + 1)]
    dp = [1] + [0] * draws
    for _ in range(groups):
        updated = [0] * (draws + 1)
        for i, count in enumerate(dp):
            if count:
                for j, ways in choices:
                    if i + j > draws:
                        break
                    updated[i + j] += count * ways
        dp = updated
    return Fraction(dp[draws], comb(groups * width, draws))


def trace(position=None):
    """One loss at a 1-based draw, otherwise all ties through the next batch.

    Neither count rule can decide by draw 320. The blocking stake is zero,
    verified at every batch start. Only the clearing wealth needs updating.
    """
    if position is not None and not 1 <= position <= DEPTH:
        raise ValueError("expected a position in the first sample")
    total, wealth, path = 0, SCALE, []
    for start in range(0, DEPTH + BATCH, BATCH):
        v = Fraction(total, start + 32)
        q = Fraction(total + 4, start + 32) - v**2

        def stake(sign, boundary):
            u = Fraction(boundary - sign * total, N - start)
            delta = u - sign * v
            return max(0, min(230, floor(256 * delta * (1 - u) / (q + delta**2))))

        a = stake(1, K)
        if stake(-1, 1 - K) != 0:
            raise ArithmeticError("nonzero blocking stake")
        for i in range(start, start + BATCH):
            remaining, need = N - i, K - total
            loss = int(i + 1 == position)
            divisor = 256 * (remaining - need)
            wealth = wealth * (divisor + a * (need - remaining * loss)) // divisor
            total += loss
        end = start + BATCH
        if not total - (N - end) < K <= total + (N - end):
            raise ArithmeticError("count rule decided")
        path.append((end, a, wealth))
        if wealth >= DEN * SCALE:
            return path
    raise ArithmeticError("no crossing by 320")


def bound():
    """Return the exact probability of a sufficient event for a false pass."""
    if trace()[-1][0] != DEPTH:
        raise ArithmeticError("unexpected first audit depth")
    for i in range(1, DEPTH + 1):
        expected = DEPTH if i <= BATCH else DEPTH + BATCH
        if trace(i)[-1][0] != expected:
            raise ArithmeticError(f"unexpected crossing for loss at {i}")
    # With one loss already seen, K-1 errors remain among N-DEPTH questions.
    suffix = Fraction(comb(N - DEPTH - K + 1, BATCH), comb(N - DEPTH, BATCH))
    single = Fraction(BATCH, DEPTH) + Fraction(DEPTH - BATCH, DEPTH) * suffix
    rows = []
    tail = Fraction(1)
    # Four or more sampled items imply at least two observed losses.
    for m in range(WIDTH - K + 2):
        next_tail = minimum_tail(GROUPS, WIDTH, DEPTH, m + 1)
        probability = tail - next_tail
        tail = next_tail
        zero = Fraction(comb(WIDTH - K, m), comb(WIDTH, m))
        one = Fraction(K * comb(WIDTH - K, m - 1), comb(WIDTH, m)) if m else Fraction(0)
        rows.append((m, probability, zero, one, probability * (zero + one * single)))
    return rows, single, sum(row[-1] for row in rows)


if __name__ == "__main__":
    rows, single, lower = bound()
    if lower <= Fraction(2, DEN):
        raise ArithmeticError("witness no longer exceeds the two-audit budget")
    print("Least sampled stratum among 32 equal groups of 64")
    print("m   P(min=m)     P(0|min)     P(1|min)     Contribution")
    for m, *values in rows:
        print(m, " ".join(f"{float(x):12.9f}" for x in values))
    print(f"One-loss sufficient event probability {float(single):.12f}")
    print(f"False pass lower bound {float(lower):.12f} > {2 / DEN:.3f}")
