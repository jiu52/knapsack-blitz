"""Exact dynamic programs for bounded integer dimensions.

Two engines live here.  ``packed_dp`` runs the classic capacity (or
value) DP with every table cell packed into a single Python integer,
so one big-int shift/add updates the whole row.  When values track
weights with a near-constant bonus, ``fixed_count_optimum`` instead
fixes the item count and tracks achievable swaps in a bitset.
"""


def solve_dense(core, room, total, lower):
    """Exact core optimum, never below the incumbent ``lower``."""
    if 16 <= len(core) <= 512 and room <= 100_000:
        w, v = core[0]
        w2, v2 = core[-1]
        # Bonus v - w roughly constant across the core: try the
        # fixed-cardinality path first, it is far cheaper there.
        if v > w and abs((v - w) - (v2 - w2)) <= max(2, (v - w) // 16):
            exact = fixed_count_optimum(core, room)
            if exact is not None:
                return max(lower, exact)
    return packed_dp(core, room, total)


def packed_dp(items, room, total_value):
    """DP over whichever dimension is smaller, packed into one int.

    Each cell is a fixed-width field with a guard bit on top.  The
    update adds a shifted copy of the table and keeps, per field,
    only the nonnegative part of the difference -- that is exactly
    the per-cell max, computed for all cells at once.
    """
    by_value = total_value < room
    if by_value:
        # Cell p stores remaining capacity + 1 for profit p.
        limit, table = total_value, room + 1
        bits = (2 * table).bit_length()
    else:
        # Cell c stores the best profit within capacity c.
        limit, table = room, 0
        bits = total_value.bit_length()
    width = bits + 1
    mask = (1 << ((limit + 1) * width)) - 1
    ones = mask // ((1 << width) - 1)   # a 1 in every field
    guards = ones << bits               # the guard bit of every field
    for weight, value in items:
        if by_value:
            moved = (table << (value * width)) & mask
            delta = ((1 << bits) - weight) * ones + moved - table
        else:
            moved = ((table + value * ones) << (weight * width)) & mask
            delta = (moved | guards) - table
        # The guard survives exactly where the new field wins.
        higher = delta & guards
        table += delta & (higher - (higher >> bits))
    if by_value:
        return (table.bit_length() - 1) // width
    return table >> (limit * width)


def fixed_count_optimum(items, capacity):
    """Best k-item answer, certified against every smaller count.

    ``k`` is the largest feasible cardinality (the k lightest items
    fit, k+1 do not).  Any k-item set is reached from the k lightest
    by equal-size swaps; a bitset records which (extra weight, bonus
    change) pairs those swaps can achieve.  The result is accepted
    only if it also beats the bound for all smaller counts.
    """
    items = sorted(items)
    spare, base = capacity, 0
    for k, (weight, value) in enumerate(items):
        if weight > spare:
            break
        spare -= weight
        base += value
    else:
        return base
    if not k:
        return 0
    top_bonus = max(value - weight for weight, value in items)
    if top_bonus <= 0:
        return None
    smaller_bound = capacity + (k - 1) * top_bonus
    threshold = items[k - 1][0]

    # How many swaps can the spare capacity possibly pay for?  Even
    # the cheapest exchanges cost this much extra weight.
    min_cost, max_swaps = 0, 0
    while max_swaps < min(k, len(items) - k):
        min_cost += items[k + max_swaps][0] - items[k - max_swaps - 1][0]
        if min_cost > spare:
            break
        max_swaps += 1
    if not max_swaps:
        return base if base >= smaller_bound else None

    # Candidates close enough to the threshold to take part in a
    # swap, recorded as (weight distance, bonus).
    left = []
    for weight, value in reversed(items[:k]):
        if items[k][0] - weight > spare:
            break
        left.append((threshold - weight, value - weight))
    right = []
    for weight, value in items[k:]:
        if weight - threshold > spare:
            break
        right.append((weight - threshold, value - weight))

    bonuses = [bonus for _, bonus in left + right]
    low = min(bonuses)
    bias = max_swaps * (max(bonuses) - low)
    stride = 2 * bias + 1
    bits = stride * (spare + 1)
    if bits * max_swaps * (len(left) + len(right)) > 32_000_000:
        return None
    mask = (1 << bits) - 1
    # table[v] is a bitset over (cost, bonus error): a set bit at
    # cost * stride + bias + error means that change is achievable
    # with v vacancies open.  Removing a light item opens one,
    # adding a heavy item fills one.
    table = [1 << bias] + [0] * max_swaps
    for i, (cost, bonus) in enumerate(left):
        shift = cost * stride - (bonus - low)
        if shift >= 0:
            for vacant in range(min(max_swaps, i + 1), 0, -1):
                table[vacant] |= (table[vacant - 1] << shift) & mask
        else:
            for vacant in range(min(max_swaps, i + 1), 0, -1):
                table[vacant] |= table[vacant - 1] >> -shift
    for cost, bonus in right:
        shift = cost * stride + (bonus - low)
        for vacant in range(max_swaps):
            table[vacant] |= (table[vacant + 1] << shift) & mask

    # Closed swaps only (no vacancy): best gain over all costs.
    active = table[0]
    rowmask = (1 << stride) - 1
    gain = 0
    for cost in range((active.bit_length() - 1) // stride, -1, -1):
        if cost + bias <= gain:
            break
        row = (active >> (cost * stride)) & rowmask
        if row:
            gain = max(gain, cost + row.bit_length() - 1 - bias)
    best = base + gain
    return best if best >= smaller_bound else None
