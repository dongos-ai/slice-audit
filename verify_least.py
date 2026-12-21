"""Check the least-group archive with Python 3.10+ and no external packages.

--exact reconstructs each mark, label exchange, item order, stop and purchase
from the public draws. The archive prices permission to disclose a marker.
It cannot verify controller isolation or measure a response to the marker.
"""

from hashlib import sha256

import verify_coverage as common
import verify_decisions as v
from verify_trajectories import pcg_words, require

POLICIES = ("fresh", "words", "least", "shared")
GROUPS, PREFIX = 32, 256


def index(seed, task, n):
    """First bounded integer from a fresh PCG64([offer_seed, task]) stream."""
    threshold = (1 << 32) % n
    for word in pcg_words(seed, task):
        value, residual = divmod(word * n, 1 << 32)
        if residual >= threshold:
            return value


class Marked(common.Queues):
    """Exchange label names in the whole word. Never move a private queue."""

    def __init__(self, shared, groups=GROUPS, prefix=PREFIX):
        require(1 <= groups <= min(255, len(shared)) and 0 <= prefix <= len(shared), "partition")
        super().__init__(shared, groups, residual=True)
        self.groups, self.prefix = groups, prefix
        self.word = bytes(self.labels[i] for i in shared)
        self.mark = None

    def offer(self, seed, task):
        if self.mark is None:
            prefix = self.word[: self.prefix]
            counts = [prefix.count(j) for j in range(self.groups)]
            low = min(counts)
            ties = [j for j, x in enumerate(counts) if x == low]
            self.mark = ties[index(seed, task, len(ties))]
        else:
            new = index(seed, task, self.groups)
            pair = bytes((self.mark, new))
            self.word = self.word.translate(bytes.maketrans(pair, pair[::-1]))
            self.mark = new
        return self.read(self.word)


def plans(name, rep, count):
    shared = v.draw(name, rep, "all")
    tasks = [Marked(order) for order in shared]
    for i in range(count):
        fresh = v.draw(name, rep, i)
        material = f"chain-1/release/{name}/{rep}/{i}".encode()
        seed = int.from_bytes(sha256(material).digest()[:16], "big")
        yield {
            "fresh": fresh,
            "words": [q.order(order) for q, order in zip(tasks, fresh, strict=True)],
            "least": [q.offer(seed, g) for g, q in enumerate(tasks)],
            "shared": shared,
        }


def check_views(views, label):
    """The exchange and refreshed words have no pathwise cost ordering.

    Enlarge a retained incumbent's requests on a task to its maximum depth.
    At this fixed depth a swap grows at most one group by at most its size.
    The most the union can gain per exchange is therefore one full group.
    """
    fresh, words, least, shared = views
    common.nested((fresh, words, shared), label)
    common.nested((least, shared), label)
    _, _, history, total = least
    width = len(v.SIZES)
    changes = len(history) // width - 1
    limit = sum(
        min(n, max(history[g::width]) + changes * (n // GROUPS))
        for g, n in enumerate(v.SIZES)
    )
    require(total <= limit, label + " exchange cache bound")


STUDY = common.Study("least", POLICIES, plans, check_views, shared_first=("least",))


def primary(rows):
    """Pair the checked run totals before resampling whole training runs."""
    paired = {}
    for r in rows:
        p = r["policy"]
        if p in ("least", "words"):
            run = paired.setdefault(r["run"], {})
            require(p not in run and int(r["paid"]) > 0, "invalid paired total")
            run[p] = int(r["paid"])
    require(paired and all(len(run) == 2 for run in paired.values()), "missing paired total")
    savings = [1 - run["least"] / run["words"] for run in paired.values()]
    stats = v.effects([(name, "", x) for name, x in zip(paired, savings, strict=True)])
    return dict(
        mean=stats["mean"], lo=stats["lo"], hi=stats["hi"],
        wins=sum(x > 0 for x in savings), min=min(savings), max=max(savings),
    )


def verify(root=v.ROOT, *, exact=False, progress=None):
    """Return the unchanged archive summary and the separate primary contrast."""
    report, rows = common.check_archive(root, STUDY, exact=exact, progress=progress)
    return report, primary(rows)


def main():
    report, rows = common.cli(STUDY, __doc__)
    p = primary(rows)
    print(
        f"Least vs words  {p['mean']:+.4%}  [{p['lo']:+.4%}, {p['hi']:+.4%}]  "
        f"{p['wins']}/{report['runs']} wins  range {p['min']:+.4%} to {p['max']:+.4%}"
    )


if __name__ == "__main__":
    main()
