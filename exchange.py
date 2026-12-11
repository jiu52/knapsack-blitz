"""Exact subset joins for large integer dimensions.

Used when the core has at most 30 items but both capacity and total
value are far too large for a DP table.  Subsets are packed into
single integers (weight in the high field, profit in the low), so
sorting and binary search work on plain ints.
"""

from bisect import bisect_right


def subset_sums(items):
    """All subset sums, sorted.

    Doubling keeps two ordered runs side by side, which lets
    list.sort merge them in linear time.
    """
    sums = [0]
    for item in items:
        sums += [p + item for p in sums]
        sums.sort()
    return sums


def half_join(items, room, total_value):
    """Meet in the middle: sweep one half against the other.

    The low field of every packed key holds the complete profit, so
    a single sweep with a running best over the left half answers
    every right-half subset in order.
    """
    bits = total_value.bit_length()
    low = (1 << bits) - 1
    limit = ((room + 1) << bits) - 1
    pairs = [(w << bits) + v for w, v in items]
    mid = len(pairs) // 2
    left = subset_sums(pairs[:mid])
    right = subset_sums(pairs[mid:])
    left.append(max(left[-1], limit) + 1)   # sentinel past the end
    states = iter(left)
    point = next(states)
    best = left_best = 0
    while right[-1] > limit:
        right.pop()
    for pair in reversed(right):
        bound = limit - pair
        while point <= bound:
            value = point & low
            if value > left_best:
                left_best = value
            point = next(states)
        value = left_best + (pair & low)
        if value > best:
            best = value
    return best


def _flips(flips, budget):
    """All (loss, space, profit) changes within one outer group."""
    states = [(0, 0, 0)]
    for loss, space, profit in flips:
        states += [(a + loss, b + space, c + profit)
                   for a, b, c in states if a + loss <= budget]
    return sorted(states)


def _exchange_search(items, split, room, prefix, best, inner_size):
    """Exact optimum via low-loss inner items plus outer flips.

    The items nearest the break (smallest reduced-cost loss) form
    the inner group; every attainable inner profit is precomputed
    as a packed key, so any outer selection is scored by one binary
    search.  Outer flips are enumerated in two halves under a loss
    budget derived from the incumbent.  Returns None if the pair
    budget runs out, leaving certification to the caller.
    """
    bw, bv = items[split]
    upper = prefix * bw + room * bv
    order = sorted((abs(v * bw - w * bv), i)
                   for i, (w, v) in enumerate(items))
    inner, outer = [], []
    for j, (loss, i) in enumerate(order):
        w, v = items[i]
        if j < inner_size:
            inner.append((w, v))
            if i < split:
                room += w
                prefix -= v
        else:
            outer.append((loss, w, -v) if i < split else (loss, -w, v))

    bits = sum(v for _, v in inner).bit_length()
    mask = (1 << bits) - 1
    states = subset_sums([(w << bits) + v for w, v in inner])
    # values[t] = best inner profit among the first t packed keys.
    # The leading sentinel keeps a negative capacity infeasible: no
    # outer selection can offset it back into a valid incumbent.
    values = [-1 - sum(v for _, v in items)]
    peak = 0
    for point in states:
        value = point & mask
        if value > peak:
            peak = value
        values.append(peak)
    # The last key for a capacity carries every profit in its low
    # field, so one bisect finds the best inner completion.
    room = (room << bits) + mask
    outer = [(cost, space << bits, value) for cost, space, value in outer]

    best = max(best, prefix + values[bisect_right(states, room)])
    for _, space, profit in outer:
        candidate = prefix + profit + values[bisect_right(states, room + space)]
        if candidate > best:
            best = candidate
    for _, space, profit in _flips(outer[:8], upper - (best + 1) * bw):
        candidate = prefix + profit + values[bisect_right(states, room + space)]
        if candidate > best:
            best = candidate

    allowance = upper - (best + 1) * bw
    outer = [p for p in outer if p[0] <= allowance]
    if not outer:
        return best
    left = _flips(outer[::2], allowance)
    right = _flips(outer[1::2], allowance)
    costs = [cost for cost, _, _ in right]
    budget = (1 << len(outer)) if len(outer) <= 15 else 20_000
    for cost, space, profit in left:
        if cost > allowance:
            break
        stop = bisect_right(costs, allowance - cost)
        budget -= stop
        if budget < 0:
            return None
        cap, base = room + space, prefix + profit
        for _, ds, dv in right[:stop]:
            candidate = base + dv + values[bisect_right(states, cap + ds)]
            if candidate > best:
                best = candidate
                allowance = upper - (best + 1) * bw
    return best


def _try_exchanges(items, capacity, total, incumbent):
    """Run the exchange search only at a useful loss spread.

    The spread compares the mean reduced cost with the mean spacing
    of subset profits; it only chooses how to search, never whether
    an answer is certified.
    """
    room, prefix = capacity, 0
    for split, (bw, bv) in enumerate(items):
        if bw > room:
            break
        room -= bw
        prefix += bv
    else:
        return total
    losses = sum(abs(v * bw - w * bv) for w, v in items)
    n = len(items)
    spread = (losses << n) // (n * bw * total)
    half = (n + 1) // 2
    if spread < (3 if n == 30 else 8):
        return None
    if spread < 60:
        inner_size = min(14, half - 1)
    elif spread < 900:
        inner_size = min(12, half - 2)
    else:
        inner_size = min(10, half - 3)
    return _exchange_search(items, split, room, prefix, incumbent, inner_size)


def best_subset(items, capacity, total, incumbent):
    """Exact core optimum for at most 30 items, large dimensions."""
    if len(items) >= 24:
        exact = _try_exchanges(items, capacity, total, incumbent)
        if exact is not None:
            return exact
    return half_join(items, capacity, total)
