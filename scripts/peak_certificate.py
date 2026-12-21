"""Small exact facility-location solver for certificates of all-time peak decisions.

Each accepted model/task is a possible witness. Pay once for revealing
its remaining hits, then pay per assigned rejection. A tree of integer
prices proves optimality without asking a verifier to run this search.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Witness:
    cell: tuple
    price: int
    fee: int
    covers: tuple


def _dual(menu, fee, witnesses, order):
    """Raise one block price at a time until an eligible witness is tight."""
    prices = [0] * len(menu)
    remaining = fee.copy()
    for i in order:
        value = min(witnesses[j].price + remaining[j] for j in menu[i])
        prices[i] = value
        for j in menu[i]:
            remaining[j] -= max(value - witnesses[j].price, 0)
    return prices


def _assign(menu, fee, witnesses, order):
    """Construct a feasible bill, then close or open one witness at a time."""
    chosen = set()
    for i in order:
        j = min(menu[i], key=lambda j: (
            witnesses[j].price + (0 if j in chosen else fee[j]), -len(witnesses[j].covers), j
        ))
        chosen.add(j)

    def plan(allowed):
        selected = []
        for row in menu:
            # menu rows are ordered by increasing price
            k = next((j for j in row if j in allowed), None)
            if k is None:
                return None
            selected.append(k)
        total = sum(fee[k] for k in set(selected)) + sum(witnesses[k].price for k in selected)
        return total, selected

    bill, assignment = plan(chosen)
    while True:
        chosen = set(assignment)
        previous = bill
        for j in fee:
            candidate = plan(chosen ^ {j})
            if candidate and candidate[0] < bill:
                bill, assignment = candidate
        if bill == previous:
            return bill, assignment


def _cover(blocks, witnesses):
    ids = sorted(range(len(witnesses)), key=lambda j: (witnesses[j].price, witnesses[j].fee, j))
    choices = [[j for j in ids if i in witnesses[j].covers] for i in blocks]
    best = None
    assignment = None

    def visit(bought, excluded, prepaid):
        nonlocal best, assignment
        menu = [[j for j in row if j not in excluded] for row in choices]
        if not all(menu):
            return None

        fee = {j: (0 if j in bought else witnesses[j].fee) for j in ids if j not in excluded}
        order = sorted(range(len(menu)), key=lambda i: (len(menu[i]),i))
        candidates = [order, order[::-1], list(range(len(menu))), list(reversed(range(len(menu))))]
        prices = max((_dual(menu, fee, witnesses, v) for v in candidates), key=sum)
        bound = prepaid + sum(prices)
        if best is not None and bound >= best:
            return prices

        cost, selected = _assign(menu, fee, witnesses, order)
        if not bound <= prepaid + cost:
            raise ArithmeticError("invalid lower bound")
        if best is None or prepaid + cost < best:
            best, assignment = prepaid + cost, selected
        if bound == best:
            return prices

        # A nonzero gap implies that a currently paid witness remains
        # undecided. Otherwise each block already has a zero-fee option
        # at its minimum possible price under this node's restrictions,
        # or some other unopened offer constrains that block's dual price.
        paid = [j for j in selected if fee[j]]
        improving = {
            j for i,k in enumerate(selected) if prices[i] < witnesses[k].price
            for j in menu[i] if fee[j] and witnesses[j].price < witnesses[k].price
        }
        pool = set(paid) | improving
        if not pool:
            raise ArithmeticError("branch not found")
        j = max(pool, key=lambda j: (
            sum(max(0, witnesses[k].price - witnesses[j].price)
                for i,k in enumerate(selected) if j in menu[i]),
            len(witnesses[j].covers), -fee[j], -j
        ))
        yes = visit(bought | {j}, excluded, prepaid + fee[j])
        no = visit(bought, excluded | {j}, prepaid)
        return dict(cell=list(witnesses[j].cell),buy=yes,skip=no)

    tree = visit(set(),set(),0)
    if best is None:
        raise ArithmeticError("uncoverable census")
    return best, assignment, tree


def solve(sizes, counts, drops=None):
    """Return an attainable minimum receipt and an integer lower certificate."""
    sizes = tuple(sizes)
    counts = [tuple(r) for r in counts]
    if not sizes or not counts or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("require positive sizes and an initial reference")
    drops = tuple(3*n//100 for n in sizes) if drops is None else tuple(drops)
    if any(type(v) is not int or not 0<=v<=n
           for row in [drops,*counts] for n,v in zip(sizes,row,strict=True)):
        raise ValueError("invalid drop or score")
    tasks = range(len(sizes))
    accepted, blocks = [0], []
    for i in range(1,len(counts)):
        fails = any(counts[i][t]+drops[t]<counts[j][t] for j in accepted for t in tasks)
        (blocks if fails else accepted).append(i)

    pos = [[0]*len(sizes) for _ in counts]
    neg = [[0]*len(sizes) for _ in counts]
    for t,n in enumerate(sizes):
        target = running = n - drops[t]
        for k in range(len(accepted)-1,0,-1):
            j = accepted[k]
            running = min(running, counts[j][t])
            pos[j][t] = running
            neg[accepted[k-1]][t] = target - running
    base = (len(accepted)-1) * sum(n-d for n,d in zip(sizes,drops,strict=True))

    candidates = []
    for j in accepted:
        for t,n in enumerate(sizes):
            score = counts[j][t]
            covered = tuple(i for i in blocks if j<i and counts[i][t]+drops[t]<score)
            if covered:
                candidates.append(Witness((j,t),n+drops[t]+1-score,score-pos[j][t],covered))
    extra, assignments, proof = _cover(blocks,candidates)
    for i,w in zip(blocks, assignments, strict=True):
        j,t = candidates[w].cell
        pos[j][t] = counts[j][t]
        neg[i][t] = candidates[w].price
    if sum(map(sum,pos))+sum(map(sum,neg)) != base+extra:
        raise ArithmeticError("unused opening or invalid receipt")
    return dict(accepted=accepted,paid=base+extra,positive=pos,negative=neg,proof=proof)
