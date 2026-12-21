"""Exact six-item disclosure example. Three groups of two, four slots per offer.

Every path is a hidden plan for one model with no prior scores. A path specifies
each prefix's counts and one reported minimizer. Given counts, uniformly order
the four prefix labels and the two suffix labels separately. This reconstructs
a uniform word conditional on the counts. Preserve a private random order of
the two items in each group across offers and restart every queue at its head.
Thus the number of distinct items equals the sum of groupwise maxima.

The count checks below imply the full conditional marked-word law because the
within-prefix and suffix shuffles can be independent of all marks given counts.
The ordinary swaps can equivalently relabel a single initial word. The other
couplings can preplan all the hidden randomness. They need uniformity given
earlier reports, without requiring future marks independent of earlier hidden
states. No information about counts, plans or payments reaches a selector.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement, product

GROUPS = (0, 1, 2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(i, j):
    """Name a four-item subset by the groups of its two omitted items."""
    return tuple(2 - (i, j).count(g) for g in GROUPS)


def initial():
    # Each omitted pair of items has probability 1/15. There is one way
    # to omit both in a group and four ways to omit one from each of two.
    law = {}
    for i, j in combinations_with_replacement(GROUPS, 2):
        x = counts(i, j)
        for mark in {i, j}:
            law[x, mark] = Fraction(1 if i == j else 2, 15)
    return law


def swap(x, a, b):
    y = list(x)
    y[a], y[b] = y[b], y[a]
    return tuple(y)


def swaps(length=3, *, anchor=True):
    """Enumerate paths with independent uniform new markers after the first."""
    law = Counter()
    for first, mass in initial().items():
        for suffix in product(GROUPS, repeat=length - 1):
            path = [first]
            for j in suffix:
                x, old = first if anchor else path[-1]
                path.append((swap(x, old, j), j))
            law[tuple(path)] += mass / 3 ** (length - 1)
    return law


def exception():
    """Exchange the middle plan on two equal masses with the same first two marks."""
    law = swaps()
    aa, bb, ab, bc = counts(0, 0), counts(1, 1), counts(0, 1), counts(1, 2)
    p = ((aa, 0), (bb, 1), (aa, 0))
    q = ((ab, 0), (ab, 1), (bc, 2))
    mass = law[p]
    require(mass == law[q] / 2 == Fraction(1, 135), "path masses changed")
    del law[p]
    law[q] -= mass
    law[p[0], q[1], p[2]] += mass
    law[q[0], p[1], q[2]] += mass
    return law


def optimal():
    """An unrestricted three-offer coupling attaining the lower bound below."""
    # If the first two reports agree, use their ordinary anchored coupling.
    law = Counter({p: w for p, w in swaps().items() if p[0][1] == p[1][1]})
    for a, b in product(GROUPS, repeat=2):
        if a == b:
            continue
        c = 3 - a - b
        aa, ab, ac = counts(a, a), counts(a, b), counts(a, c)
        bb, bc, cc = counts(b, b), counts(b, c), counts(c, c)
        # Conditional on first marks a,b the first column has weights
        # aa:ab:ac = 3:6:6, the second bb:ab:bc = 3:6:6. The last has
        # 1 per same-group omission and 4 per mixed omission, as required.
        for x, y, z, weight in (
            (aa, ab, aa, 1),
            (aa, ab, ac, 2),
            (ab, ab, ab, 3),
            (ab, bb, bb, 1),
            (ab, bb, ab, 1),
            (ab, bb, bc, 1),
            (ac, bc, ac, 2),
            (ac, bc, bc, 3),
            (ac, bc, cc, 1),
        ):
            ties = [j for j in GROUPS if z[j] == min(z)]
            for j in ties:
                law[(x, a), (y, b), (z, j)] += Fraction(weight, 9 * 15 * len(ties))
    return law


def tables():
    """Draw a hidden table of plans, one for each possible fresh marker.

    Pick a persistent uniform group c, then a partner r equal to c with
    probability 3/5 and each other group with probability 1/5. All plans
    omit an item of c. When the marker is j the omissions are c,j unless
    j=c, in which case they are c,r. Thus given j, double omission of j
    has probability (1/3)(3/5)=1/5. Each mixed omission j,k has probability
    1/3 + (1/3)(1/5)=2/5. Store a uniform word for each entry once.
    """
    for c, r in product(GROUPS, repeat=2):
        plans = tuple((counts(c, r if j == c else j), j) for j in GROUPS)
        yield plans, Fraction(3 if r == c else 1, 15)


def common(length):
    """Index the private plans by independent uniform marks, one per offer."""
    law = Counter()
    for plans, mass in tables():
        for path in product(plans, repeat=length):
            law[path] += mass / 3**length
    return law


def prices(length):
    """Finite-horizon prices without enumerating all marker sequences."""
    require(type(length) is int and length > 0, "need at least one offer")
    single = Fraction(1, 3) ** (length - 1)
    avoid = Fraction(2, 3) ** (length - 1)
    # With minimum zero, both swap policies buy two extra items on the
    # first changed mark. With minimum one, the anchor buys one more item
    # if a later mark names the initially full group.
    anchor = 4 + Fraction(2, 5) * (1 - single) + Fraction(4, 5) * (1 - avoid)

    # With minimum one, track expected counts of groups never full so far,
    # split into currently marked and unmarked. A never-full marked group
    # becomes full exactly when the next mark names the full group.
    marked = other = Fraction(1)
    for _ in range(length - 1):
        marked, other = (marked + other) / 3, (marked + 2 * other) / 3
    successive = 6 - Fraction(2, 5) * single - Fraction(4, 5) * (marked + other)

    # The table pays four iff all offers have the same omitted pair. When
    # c=r all three pairs differ. Otherwise two of the three entries agree.
    table = 5 - Fraction(3, 5) * single - Fraction(2, 5) * (2 * avoid + single) / 3
    # Any design pays at least five when all marks have appeared. By
    # inclusion-exclusion the chance of at least one missing mark is
    # 3*(2/3)^T - 3*(1/3)^T. This squeezes the unrestricted optimum to five.
    floor = 5 - (2 * avoid - single)
    return anchor, successive, table, floor


def limits():
    """Exact limits for anchor, successive, common omission and optimal.

    The two geometric terms vanish. In two successive swaps a never-full
    group becomes full with probability at least 1/9 (mark that group, then
    mark the full group). The expected unfilled count therefore tends to
    zero. For common omission the universal floor has the same limit.
    """
    return 4 + Fraction(2, 5) + Fraction(4, 5), 6, 5, 5


def paid(path):
    """Private queues attain this group-count lower bound on the union."""
    return sum(max(x[j] for x, _ in path) for j in GROUPS)


def check(law, length):
    """Check every report history, including tied minimizers, using exact masses."""
    expected = initial()
    reports = defaultdict(Counter)
    minima, union = Counter(), Counter()
    for path, mass in law.items():
        require(len(path) == length and isinstance(mass, Fraction) and mass > 0, "invalid path")
        past = ()
        for x, mark in path:
            require((x, mark) in expected, "invalid counts or minimizer")
            reports[past][x, mark] += mass
            past += (mark,)
        minima[tuple(min(x) for x, _ in path)] += mass
        union[paid(path)] += mass
    for t in range(length):
        for past in product(GROUPS, repeat=t):
            target = {pair: p / 3**t for pair, p in expected.items()}
            require(reports[past] == target, f"conditional marked law after {past}")
    return sum(n * p for n, p in union.items()), minima, union


def fixed_floor(length):
    """Common minimum M gives extra cost at least max_{j in past} X_last[j] - M."""
    law = initial()
    return 4 + sum(
        p * (max(x[j] for j in past) - min(x))
        for past in product(GROUPS, repeat=length - 1)
        for (x, _), p in law.items()
    ) / 3 ** (length - 1)


def unrestricted_floor():
    """Use offer two if J2 differs from J1, otherwise offer three.

    The extra bill is at least the chosen count in J1 minus its original
    minimum. On different marks the second count has mean 8/5. On equal
    marks the third order is uniform given both marks, giving mean 4/3.
    Subtract the original minimum ONCE, unconditionally. Selecting the
    second mark could bias the first minimum in an arbitrary design.
    """
    return 4 + Fraction(2, 3) * Fraction(8, 5) + Fraction(1, 3) * Fraction(4, 3) - Fraction(4, 5)


def main():
    a, s, e, o = (
        check(law, 3)[0] for law in (swaps(), swaps(anchor=False), exception(), optimal())
    )
    require(a == s == fixed_floor(3) and a - e == Fraction(1, 135), "three-offer costs")
    require(o == unrestricted_floor() and o < e, "unrestricted optimum")
    a4 = check(swaps(4), 4)[0]
    s4 = check(swaps(4, anchor=False), 4)[0]
    require(a4 == fixed_floor(4) and s4 - a4 == Fraction(4, 135), "four-offer costs")
    table = check(common(4), 4)[0]
    require((a4, s4, table) == prices(4)[:3], "finite-horizon prices")
    anchor, successive, omit, best = limits()
    print("Exact mean paid items, four planned per offer out of six.")
    print(f"Three offers   anchor {a}   successive {s}   exchange {e}   unrestricted optimum {o}")
    print(f"Four offers    anchor {a4}   successive {s4}   common omission {table}")
    print(
        f"Limit          anchor {anchor}   successive {successive}   common omission {omit}   optimum {best}"
    )


if __name__ == "__main__":
    main()
