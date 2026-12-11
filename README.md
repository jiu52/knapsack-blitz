# Knapsack Blitz

[![0/1 Knapsack Blitz on make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/jiu52/knapsack-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard)
[![Reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/jiu52/knapsack-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver for the make.fun blitz. `main.py` answers
every case exactly under the competition's input guarantees, offline,
standard library only, CPython 3.13. `dense.py` and `exchange.py`
sit beside it and are imported only for the cases that need them.

## Run

The competition runs `python3.13 main.py` once per input file with
`/input/<id>.in` present and `/output` existing; the solver writes
one integer per case to `/output/<id>.out`, in input order. Input:
first line is the case count, each case is `N W` followed by `N`
lines of `weight value`.

Local check against the kit's public files (kit unpacked at `../kit`):
[Competition kit](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/kit)

```sh
mkdir -p out
python3.13 main.py ../kit/examples/input out
for answer in ../kit/examples/reference/*.out
do
    cmp "$answer" "out/$(basename "$answer")" || exit 1
done
```

## How it works

Large certified shapes take guarded fast paths: rows that are
overweight by digit length are skipped while streaming, batches
where the kit guarantees every usable item fits are summed directly,
and a weight-one check can certify that the best unit items fill the
knapsack. Every guard declines to the general parser when its
promise does not hold.

The general solver sorts by density (float division only where the
product bound keeps ratios distinct, scaled integer quotients
otherwise). The fractional greedy fill gives an upper bound; topping
up the greedy prefix and re-optimising a small window around the
break item give incumbents. Reduced-cost fixing then decides every
item whose loss against the fractional solution exceeds the slack,
leaving a small core. Small cores close by bounded branch-and-bound.
Bounded dimensions go to `dense.py`: a DP whose cells are packed
into one Python integer, plus a fixed-cardinality bitset path for
values that track weights with a near-constant bonus. Cores up to 30
items with large dimensions go to `exchange.py`: low-loss inner
items are precomputed as packed subset keys, outer flips are scored
by binary search, and a two-half sweep certifies anything the
exchange search cannot. All pruning is integer arithmetic; every
answer is exact.

## Public results

The kit's local grader awarded **100/100** on the four public files
(32 instances), reproduced on rerun:

```sh
node ../kit/cli/makefun.mjs grade-local --kit ../kit --bot . --driver process --worktree
```

| Public file | Instances | Time cap | Cold elapsed | Warm CPU |
| --- | ---: | ---: | ---: | ---: |
| `ex1-brief` | 1 | 1.0 s | 41.87 ms | 2.81 µs |
| `ex2-brief` | 2 | 1.0 s | 41.91 ms | 2.71 µs |
| `ex3-edges` | 9 | 1.0 s | 42.17 ms | 15.77 µs |
| `p1-practice` | 20 | 1.6 s | 44.20 ms | 1.478 ms |

Cold elapsed is the median of 31 fresh processes including startup
and file I/O (Windows, CPython 3.13.17, one logical CPU of an Intel
Core i7-11800H); warm CPU is the median of nine repeated batches.
Correctness was additionally checked against exhaustive enumeration
on over ten thousand small instances and targeted boundary cases.

The competition first requires all ten hidden files to pass, then a
qualifying wall-clock trial selects nine entrants for a CPU timing
heat. [Competition rules and kit](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/kit)
