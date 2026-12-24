"""Exact minimum set cover, least CPU.

Bitmask sets (U <= 40 fits a Python int), dedupe + dominated-set
removal, then iterative-deepening DFS proving k = LB, LB+1, ...
LB from the largest set sizes. Each node: frequency-count bound
(the budget largest new-coverage counts must reach the uncovered
bit count), which also yields a minimum useful candidate size;
branch on the uncovered element with fewest viable candidates
(full scan while budget >= 3, lowest static degree below that),
candidates bucketed by new coverage descending, dominated
candidates skipped, transposition table of failed masks.
"""
import os
import sys

BC = int.bit_count
sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1
    union = 0
    uniq = set()
    for m in masks:
        if m:
            uniq.add(m)
            union |= m
    if union != full:
        return -1
    sets = sorted(uniq, key=BC, reverse=True)
    if sets[0] == full:
        return 1
    maxpop = BC(sets[0])
    if BC(sets[-1]) != maxpop:
        kept = []
        for s in sets:
            if not any(s | t == t for t in kept):
                kept.append(s)
        sets = kept
    elem_idx = [[] for _ in range(U)]
    for i, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            elem_idx[b.bit_length() - 1].append(i)
            m ^= b
    elem_idx = [tuple(c) for c in elem_idx]
    order_bits = tuple(
        (1 << e, e)
        for e in sorted(range(U), key=lambda e: len(elem_idx[e]))
    )
    lb = (U + maxpop - 1) // maxpop
    acc = 0
    for i, s in enumerate(sets, 1):
        acc += BC(s)
        if acc >= U:
            if i > lb:
                lb = i
            break
    failed = {}
    sets_t = tuple(sets)

    def can(unc, budget):
        if not unc:
            return True
        bits = BC(unc)
        if bits > budget * maxpop:
            return False
        if budget == 1:
            e = (unc & -unc).bit_length() - 1
            for i in elem_idx[e]:
                if sets_t[i] & unc == unc:
                    return True
            return False
        prev = failed.get(unc, -1)
        if prev >= budget:
            return False
        freq = [0] * (maxpop + 1)
        if budget >= 3:
            counts = [BC(s & unc) for s in sets_t]
            for c in counts:
                freq[c] += 1
        else:
            counts = None
            for s in sets_t:
                freq[BC(s & unc)] += 1
        need = bits
        take = budget
        top_prev = 0
        take_prev = budget - 1
        c = maxpop
        while c:
            f = freq[c]
            if f:
                if take:
                    t = f if f < take else take
                    need -= t * c
                    take -= t
                if take_prev:
                    t = f if f < take_prev else take_prev
                    top_prev += t * c
                    take_prev -= t
                if not take and not take_prev:
                    break
            c -= 1
        if need > 0:
            failed[unc] = budget
            return False
        min_c = bits - top_prev
        if counts is not None:
            best = None
            e = order_bits[0][1]
            for bit, cand_e in order_bits:
                if unc & bit:
                    viable = 0
                    for i in elem_idx[cand_e]:
                        if counts[i] >= min_c:
                            viable += 1
                    if best is None or viable < best:
                        best = viable
                        e = cand_e
                        if viable <= 1:
                            break
        else:
            for bit, e in order_bits:
                if unc & bit:
                    break
        buckets = [[] for _ in range(maxpop + 1)]
        if counts is not None:
            for i in elem_idx[e]:
                buckets[counts[i]].append(sets_t[i])
        else:
            for i in elem_idx[e]:
                s = sets_t[i]
                buckets[BC(s & unc)].append(s)
        tried = []
        for c in range(maxpop, 0, -1):
            if c < min_c:
                break
            for s in buckets[c]:
                new = s & unc
                dominated = False
                for t in tried:
                    if new | t == t:
                        dominated = True
                        break
                if dominated:
                    continue
                tried.append(new)
                if can(unc & ~s, budget - 1):
                    return True
        if budget > prev:
            failed[unc] = budget
        return False

    k = lb
    while not can(full, k):
        k += 1
    return k


def solve(data):
    nums = iter(map(int, data.split()))
    t = next(nums, 0)
    out = []
    for _ in range(t):
        U = next(nums)
        M = next(nums)
        masks = []
        for _ in range(M):
            k = next(nums)
            m = 0
            for _ in range(k):
                m |= 1 << next(nums)
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
