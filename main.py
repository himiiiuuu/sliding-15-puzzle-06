"""Sliding 15-Puzzle Blitz: exact fastest solver.

A* over the board with an admissible bound: Manhattan distance plus,
for each of four disjoint 5-5-5 partitions of the tiles, the largest
partition sum of precomputed additive pattern-database extras.  Each
group table stores, for every placement of its five tiles, how much
the exact abstract cost (fewest moves of that group's own tiles,
blank anywhere) exceeds the group's Manhattan sum, rounded down to
an even number; Manhattan plus any one partition's extras therefore
never overshoots the true optimum, so the first time the goal is
popped its g is the proven minimum.

Tables ship as base64 text (tables.txt): twelve raw-deflate streams,
one per group, decompressed straight into the twelve 1 MiB tables.
Easy files never load them: when every board's Manhattan distance is
small, a plain Manhattan A* runs first under a shared expansion
budget, and only boards it cannot finish fall back to the tables.
"""

import binascii
import gc
import mmap
import os
import zlib

gc.disable()

# Four partitions of tiles 1..15 into three groups of five; the order
# of tiles inside a group is the slot order of its table key.
PARTS = (
    ((2, 1, 3, 4, 6), (10, 9, 5, 13, 14), (11, 8, 7, 12, 15)),
    ((2, 1, 5, 6, 10), (4, 3, 7, 8, 12), (9, 11, 13, 14, 15)),
    ((6, 5, 1, 9, 13), (3, 2, 4, 7, 8), (11, 10, 12, 14, 15)),
    ((2, 1, 5, 6, 7), (9, 10, 13, 14, 15), (8, 4, 3, 11, 12)),
)

# Byte length of each group's raw-deflate stream inside the decoded
# blob, in partition-then-group order (filled in from the generator).
STREAM_LENS = (50491, 57780, 55812, 60035, 54163, 56857, 52880, 55805,
               55709, 48490, 46992, 55685)

GOAL = 0
for _t in range(1, 16):
    GOAL |= _t << (4 * (_t - 1))

# MANH[tile * 16 + cell]: Manhattan distance of tile from its home.
MANH = [0] * 256
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _col = divmod(_c, 4)
        MANH[_t * 16 + _c] = abs(_r - _gr) + abs(_col - _gc)

# CELLS[blank]: cells a tile can slide from into the blank.
CELLS = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    _ns = []
    if _r > 0:
        _ns.append(_b - 4)
    if _r < 3:
        _ns.append(_b + 4)
    if _c > 0:
        _ns.append(_b - 1)
    if _c < 3:
        _ns.append(_b + 1)
    CELLS.append(tuple(_ns))
CELLS = tuple(CELLS)

GT = None      # twelve group tables, each 1 MiB of bytes
NEIGH2 = None  # NEIGH2[blank][prev_blank + 1]: child rows, no undo


def load_tables():
    """Decode tables.txt and build the per-blank child tables."""
    global GT, NEIGH2
    if GT is not None:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    fd = os.open(os.path.join(here, "tables.txt"), os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            blob = binascii.a2b_base64(mm)
        finally:
            mm.close()
    finally:
        os.close(fd)
    view = memoryview(blob)
    tables = []
    off = 0
    for length in STREAM_LENS:
        tables.append(zlib.decompress(view[off:off + length], -15, 1 << 20))
        off += length
    GT = tables

    # For each tile and partition: its group table, the key shift of
    # its slot inside that group's 20-bit key, and the shift of that
    # key inside the packed 12-key integer.  KCOEF[t] folds the four
    # packed-key shifts so a slide of dpos cells updates every
    # partition's key with one multiply-add.
    tg = [None] * 16
    kcoef = [0] * 16
    for t in range(1, 16):
        flat = []
        coef = 0
        for p in range(4):
            for gi in range(3):
                group = PARTS[p][gi]
                if t in group:
                    ks = 4 * (4 - group.index(t))
                    g = p * 3 + gi
                    flat += [GT[g], ks, 20 * g]
                    coef += 1 << (20 * g + ks)
        tg[t] = tuple(flat)
        kcoef[t] = coef

    # NEIGH[blank]: one entry per neighbouring cell nb, holding the
    # cell, its nibble shift, and a row indexed by the tile that
    # slides from nb into blank.  Each row entry precomputes the
    # board delta, Manhattan delta, packed-key delta, and per
    # partition (table, key delta, packed-key shift).
    neigh = []
    for blank in range(16):
        entries = []
        for nb in CELLS[blank]:
            dpos = blank - nb
            coef = (1 << (4 * blank)) - (1 << (4 * nb))
            row = [None] * 16
            for t in range(1, 16):
                flat = tg[t]
                row[t] = (
                    t * coef,
                    MANH[t * 16 + blank] - MANH[t * 16 + nb],
                    dpos * kcoef[t],
                    flat[0], dpos << flat[1], flat[2],
                    flat[3], dpos << flat[4], flat[5],
                    flat[6], dpos << flat[7], flat[8],
                    flat[9], dpos << flat[10], flat[11],
                )
            entries.append((nb, 4 * nb, tuple(row)))
        neigh.append(tuple(entries))

    # Drop the undo move (back to prev_blank) once, here, so the
    # search loop never tests for it.
    NEIGH2 = tuple(
        tuple(
            tuple(e for e in neigh[blank] if e[0] != prev)
            for prev in range(-1, 16)
        )
        for blank in range(16)
    )


def solve_pdb(tiles):
    """Exact optimum via A* with the partition-table bound."""
    board = 0
    pos = [0] * 16
    manh = 0
    for i, t in enumerate(tiles):
        board |= t << (4 * i)
        pos[t] = i
        manh += MANH[t * 16 + i]
    blank = pos[0]

    # Per partition, s = sum of the three group extras (Manhattan is
    # carried separately in the node); kpack packs the twelve 20-bit
    # group keys, group g at shift 20*g.
    sums = []
    kpack = 0
    for p in range(4):
        total = 0
        for gi in range(3):
            key = 0
            for slot, t in enumerate(PARTS[p][gi]):
                key |= pos[t] << (4 * (4 - slot))
            g = p * 3 + gi
            total += GT[g][key]
            kpack |= key << (20 * g)
        sums.append(total)
    s0, s1, s2, s3 = sums
    top = s0
    if s1 > top:
        top = s1
    if s2 > top:
        top = s2
    if s3 > top:
        top = s3

    # Flat buckets indexed by f; a used bucket is a list of 129
    # stacks, one per g (index 0..127), with the largest live g kept
    # at index 128.  The bound is admissible but not consistent (h
    # can fall by more than one per move), so a child's f may land
    # below the current f and cur_f must follow it down.
    buckets = [None] * 256
    root = (board, blank, -1, manh, s0, s1, s2, s3, kpack)
    stacks = [None] * 129
    stacks[0] = [root]
    stacks[128] = 0
    cur_f = manh + top
    buckets[cur_f] = stacks
    best = {board: 0}
    best_get = best.get
    neigh2 = NEIGH2
    goal = GOAL

    while True:
        stacks = buckets[cur_f]
        if stacks is None:
            cur_f += 1
            continue
        mg = stacks[128]
        while mg >= 0 and not stacks[mg]:
            mg -= 1
        if mg < 0:
            buckets[cur_f] = None
            cur_f += 1
            continue
        stacks[128] = mg
        node = stacks[mg].pop()
        board, blank, prev, manh, s0, s1, s2, s3, kpack = node
        if best_get(board) != mg:
            continue
        if board == goal:
            return mg
        ng = mg + 1
        for nb, shift, row in neigh2[blank][prev + 1]:
            t = (board >> shift) & 15
            (bdelta, dm, dk,
             tab0, kd0, ksh0, tab1, kd1, ksh1,
             tab2, kd2, ksh2, tab3, kd3, ksh3) = row[t]
            cboard = board + bdelta
            if best_get(cboard, 99) <= ng:
                continue
            best[cboard] = ng
            ok0 = (kpack >> ksh0) & 1048575
            cs0 = s0 + tab0[ok0 + kd0] - tab0[ok0]
            ok1 = (kpack >> ksh1) & 1048575
            cs1 = s1 + tab1[ok1 + kd1] - tab1[ok1]
            ok2 = (kpack >> ksh2) & 1048575
            cs2 = s2 + tab2[ok2 + kd2] - tab2[ok2]
            ok3 = (kpack >> ksh3) & 1048575
            cs3 = s3 + tab3[ok3 + kd3] - tab3[ok3]
            cmanh = manh + dm
            top = cs0
            if cs1 > top:
                top = cs1
            if cs2 > top:
                top = cs2
            if cs3 > top:
                top = cs3
            f = ng + cmanh + top
            child = (cboard, nb, blank, cmanh,
                     cs0, cs1, cs2, cs3, kpack + dk)
            cstacks = buckets[f]
            if cstacks is None:
                cstacks = [None] * 129
                cstacks[128] = ng
                cstacks[ng] = [child]
                buckets[f] = cstacks
            else:
                stack = cstacks[ng]
                if stack is None:
                    cstacks[ng] = [child]
                else:
                    stack.append(child)
                if ng > cstacks[128]:
                    cstacks[128] = ng
            if f < cur_f:
                cur_f = f


def solve_manh(tiles, limit):
    """Exact optimum via Manhattan-only A*, giving up past `limit`
    expansions.  Returns (answer or None, expansions used)."""
    board = 0
    blank = 0
    manh = 0
    for i, t in enumerate(tiles):
        board |= t << (4 * i)
        if t == 0:
            blank = i
        manh += MANH[t * 16 + i]
    buckets = [None] * 256
    stacks = [None] * 129
    stacks[0] = [(board, blank, -1, manh)]
    stacks[128] = 0
    cur_f = manh
    buckets[cur_f] = stacks
    best = {board: 0}
    best_get = best.get
    cells = CELLS
    manh_tab = MANH
    goal = GOAL
    expansions = 0

    while True:
        stacks = buckets[cur_f]
        if stacks is None:
            cur_f += 1
            continue
        mg = stacks[128]
        while mg >= 0 and not stacks[mg]:
            mg -= 1
        if mg < 0:
            buckets[cur_f] = None
            cur_f += 1
            continue
        stacks[128] = mg
        board, blank, prev, manh = stacks[mg].pop()
        if best_get(board) != mg:
            continue
        if board == goal:
            return mg, expansions
        expansions += 1
        if expansions > limit:
            return None, expansions
        ng = mg + 1
        coef_base = 1 << (4 * blank)
        for nb in cells[blank]:
            if nb == prev:
                continue
            t = (board >> (4 * nb)) & 15
            cboard = board + t * (coef_base - (1 << (4 * nb)))
            if best_get(cboard, 99) <= ng:
                continue
            best[cboard] = ng
            cmanh = manh + manh_tab[t * 16 + blank] - manh_tab[t * 16 + nb]
            f = ng + cmanh
            child = (cboard, nb, blank, cmanh)
            cstacks = buckets[f]
            if cstacks is None:
                cstacks = [None] * 129
                cstacks[128] = ng
                cstacks[ng] = [child]
                buckets[f] = cstacks
            else:
                stack = cstacks[ng]
                if stack is None:
                    cstacks[ng] = [child]
                else:
                    stack.append(child)
                if ng > cstacks[128]:
                    cstacks[128] = ng
            if f < cur_f:
                cur_f = f


def solve_file(nums):
    boards = [nums[i:i + 16] for i in range(0, len(nums) - 15, 16)]
    answers = [None] * len(boards)
    manh0 = []
    for tiles in boards:
        total = 0
        for i, t in enumerate(tiles):
            total += MANH[t * 16 + i]
        manh0.append(total)

    # Easy file: try Manhattan-only first, without touching the
    # tables, under one shared expansion budget for the whole file.
    if boards and max(manh0) <= 24:
        budget = 8000
        for i, tiles in enumerate(boards):
            if budget <= 0:
                break
            ans, used = solve_manh(tiles, budget)
            budget -= used
            if ans is None:
                break
            answers[i] = ans

    if any(a is None for a in answers):
        load_tables()
        for i, tiles in enumerate(boards):
            if answers[i] is None:
                answers[i] = solve_pdb(tiles)
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = [int(x) for x in fh.read().split()]
        answers = solve_file(nums)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write("".join("%d\n" % a for a in answers))


if __name__ == "__main__":
    main()
