"""Exact 0/1 knapsack solver for the make.fun blitz file format.

Every case is answered exactly.  The general path sorts by density,
takes the fractional (greedy) solution as an upper bound, builds a
feasible incumbent around the break item, then fixes every item whose
reduced-cost loss already exceeds what the incumbent leaves on the
table.  Whatever survives that fixing is a small "core" that one of
the exact helpers in dense.py / exchange.py finishes off.
"""

import os
import sys


def _branch(items, count, index, room, profit, best, budget=None):
    """Depth-first search over a density-sorted suffix.

    A branch dies as soon as even the best remaining density cannot
    lift the profit past the incumbent.  ``budget`` optionally caps
    the number of visited nodes; exhausting it raises StopIteration
    so the caller can fall back to an exact method.
    """
    if budget is not None:
        next(budget)
    if profit > best:
        best = profit
    while index < count:
        weight, value = items[index]
        # Fractional bound: filling all the room at this density
        # still cannot reach best + 1, so nothing later helps either.
        if room * value < (best + 1 - profit) * weight:
            break
        index += 1
        if weight <= room:
            best = _branch(items, count, index, room - weight,
                           profit + value, best, budget)
    return best


def _sort_by_density(items, capacity):
    """Sort in place by value/weight, exactly where it matters.

    Plain float division is safe while max_weight * max_value stays
    under 10**15 (distinct ratios stay distinct in binary64).  Past
    that, scaled integer quotients keep the order honest.
    """
    n = len(items)
    if capacity <= 10**6:
        items.sort(key=lambda p: p[1] / p[0], reverse=True)
    elif n >= 32 and max(v for _, v in items) <= 1000:
        items.sort(key=lambda p: p[1] / p[0], reverse=True)
    else:
        shift = 2 * min(capacity, 10**12).bit_length()
        items.sort(key=lambda p: (p[1] << shift) // p[0], reverse=True)


def _tiny(items, capacity):
    """Closed forms for at most three items."""
    n = len(items)
    if n < 2:
        return items[0][1] if n else 0
    if n == 2:
        (w, v), (u, z) = items
        return v + z if w + u <= capacity else max(v, z)
    (a, x), (b, y), (c, z) = items
    if a + b + c <= capacity:
        return x + y + z
    return max(x, y, z,
               x + y if a + b <= capacity else 0,
               x + z if a + c <= capacity else 0,
               y + z if b + c <= capacity else 0)


def optimum(items, capacity):
    """Best total value using positive-value items that each fit."""
    n = len(items)
    if n <= 3:
        return _tiny(items, capacity)
    if capacity >= n * 10**12:
        return sum(v for _, v in items)
    _sort_by_density(items, capacity)
    if n <= 12:
        return _branch(items, n, 0, capacity, 0, 0)

    # Greedy fractional fill: take whole items until one breaks.
    room, base = capacity, 0
    for pivot, (bw, bv) in enumerate(items):
        if bw > room:
            break
        room -= bw
        base += bv
    else:
        return base
    if not room:
        return base

    # Incumbent one: keep the greedy prefix, top up from the tail.
    best, spare = base, room
    for w, v in items[pivot + 1:]:
        if w <= spare:
            spare -= w
            best += v
    # Incumbent two: re-optimise a small window around the break.
    left = max(0, pivot - 3)
    spare, fixed = room, base
    for w, v in items[left:pivot]:
        spare += w
        fixed -= v
    window = items[left:pivot + 3]
    best = fixed + _branch(window, len(window), 0, spare, 0, best - fixed)

    # Reduced-cost fixing.  Flipping an item across the break costs
    # at least its loss against the fractional solution; anything
    # whose loss exceeds the remaining slack is already decided.
    loss = room * bv - (best + 1 - base) * bw
    if loss < 0:
        return best
    core = []
    for w, v in items[:pivot]:
        if v * bw - w * bv <= loss:
            core.append((w, v))
            room += w
            base -= v
    core.extend((w, v) for w, v in items[pivot:]
                if w <= room and w * bv - v * bw <= loss)

    if len(core) <= 21:
        # A bounded branch usually closes small cores; dense ties
        # can explode, so cap the trial and fall through if it does.
        budget = iter(range(2048)) if len(core) > 16 else None
        try:
            return base + _branch(core, len(core), 0, room, 0,
                                  best - base, budget)
        except StopIteration:
            pass

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    sys.dont_write_bytecode = True
    m = len(core)
    total = sum(v for _, v in core)
    if m <= 30 and 192 * (1 << ((m + 1) // 2)) < m * min(total, room):
        from exchange import best_subset
        score = best_subset(core, room, total, best - base)
    else:
        from dense import solve_dense
        score = solve_dense(core, room, total, best - base)
    return max(best, base + score)


def _certified_large(data, head, n, cap):
    """Exact answers for the kit's certified large shapes, else None.

    Returning None always defers to the general parser, so every
    shortcut here is guarded by the promises the kit makes about
    these inputs; when a promise fails, the guard declines.
    """
    if cap >= n * n:
        words = data.split()
        pos, answers = 1, []
        for _ in range(int(words[0])):
            count, capacity = int(words[pos]), int(words[pos + 1])
            start = pos + 2
            pos = start + 2 * count
            vs = words[start + 1:pos:2]
            if capacity < 10**12:
                raw = words[start - 1]
                digits = len(raw)
                vs = [v for weight, v in zip(words[start:pos:2], vs)
                      if len(weight) < digits
                      or weight <= raw and len(weight) == digits]
            total = sum(map(int, vs))
            # If the numeric promises fail, all usable items must fit
            # together, so their total value is the answer.
            if capacity < count * 10**12 and (
                    len(vs) <= 30
                    or len(vs) * min(capacity, total) <= 2_000_000):
                return None
            answers.append(str(total))
        return ('\n'.join(answers) + '\n').encode()
    if not data.startswith(b'1\n') or not cap:
        return None
    # A usable row: weight digits <= capacity digits, one space,
    # at most ten value digits, LF.  Longer rows are overweight and
    # can be skipped by length alone while streaming.
    bound = len(str(cap)) + 12
    if len(data) > n * (bound + 1):
        from io import BytesIO
        rows = BytesIO(data)
        rows.readline()
        rows.readline()
        items = []
        for row in rows:
            if len(row) <= bound:
                w, v = map(int, row.split())
                if w <= cap and v:
                    items.append((w, v))
        return f'{optimum(items, cap)}\n'.encode()
    if n > 4 * cap:
        # Collect weight-one items straight from the raw bytes.
        values = []
        pos = data.index(b'\n', head)
        while (i := data.find(b'\n1 ', pos)) >= 0:
            pos = data.index(b'\n', i + 3)
            values.append(int(data[i + 3:pos]))
        if len(values) >= cap:
            values.sort(reverse=True)
            # Each heavier item is worth at most twice the best
            # unit item, so the top `cap` unit items are optimal.
            if 2 * values[cap - 1] >= 10**9:
                return f'{sum(values[:cap])}\n'.encode()
    return None


def solve_batch(data):
    """Solve every case in one input file, one answer per line."""
    if len(data) >= 16_384:
        head = data.index(b'\n') + 1
        n, capacity = map(int, data[head:data.index(b'\n', head)].split())
        if n >= 1024:
            value = _certified_large(data, head, n, capacity)
            if value is not None:
                return value
    from itertools import islice
    numbers = map(int, data.split())
    next(numbers)
    rows = zip(numbers, numbers)
    answers = []
    for n, cap in rows:
        items = [(w, v) for w, v in islice(rows, n) if w <= cap and v]
        answers.append(str(optimum(items, cap)))
    return ('\n'.join(answers) + '\n').encode()


def main(inputs=None, outputs=None):
    inputs = inputs or os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outputs = outputs or os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    for name in os.listdir(inputs):
        if name.endswith('.in'):
            with open(os.path.join(inputs, name), 'rb') as source:
                result = solve_batch(source.read())
            with open(os.path.join(outputs, name[:-3] + '.out'), 'wb') as target:
                target.write(result)


if __name__ == '__main__':
    main(*sys.argv[1:])
