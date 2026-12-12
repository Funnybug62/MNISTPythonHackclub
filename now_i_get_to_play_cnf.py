"""Generate a DIMACS CNF equivalent to the checks in now-i-get-to-play.cpp.

Writes now_i_get_to_play.cnf. Does not solve it.

Variables
  x(r,c,v)  1..729   cell (r,c) holds v            = 81(r-1) + 9(c-1) + v
  P(edge)            the two adjacent cells sum to a prime
  L(r,c)             component label (0/1) for the "exactly 2 components" check
  A(r,c), B(r,c)     cell is the BFS root of component 0 / 1
  reach(r,c,k)       cell is reachable from a root in <= k prime-edge steps
  (plus auxiliary counter / AND variables)
"""

from itertools import combinations

R = range(1, 10)
PRIMES = {2, 3, 5, 7, 11, 13, 17}
clauses = []
comments = []
nv = 729


def new():
    global nv
    nv += 1
    return nv


def x(r, c, v):
    return 81 * (r - 1) + 9 * (c - 1) + v


cells = [(r, c) for r in R for c in R]

# ---------------------------------------------------------------- 1. cells
for r, c in cells:
    clauses.append([x(r, c, v) for v in R])
    for a, b in combinations(R, 2):
        clauses.append([-x(r, c, a), -x(r, c, b)])

# ---------------------------------------------------------------- 2. the 23 regions (set1..set23 in the C++)
regions = [[(r, c) for c in R] for r in R] + [[(r, c) for r in R] for c in R]
regions += [
    [(1,1),(1,2),(1,3),(2,1),(2,2),(2,3),(3,1),(3,2),(3,3)],
    [(1,6),(1,7),(1,8),(1,9),(2,5),(2,6),(2,7),(2,8),(2,9)],
    [(4,5),(4,6),(4,7),(5,5),(5,6),(5,7),(6,5),(6,6),(6,7)],
    [(7,1),(7,2),(7,3),(8,1),(8,2),(8,3),(9,1),(9,2),(9,3)],
    [(8,4),(8,5),(8,6),(8,7),(9,4),(9,5),(9,6),(9,7),(9,8)],
]
for reg in regions:
    for v in R:
        clauses.append([x(r, c, v) for r, c in reg])
        for (r1, c1), (r2, c2) in combinations(reg, 2):
            clauses.append([-x(r1, c1, v), -x(r2, c2, v)])

# ---------------------------------------------------------------- 3. prime-edge variables P <-> (a+b prime)
P = {}
for r, c in cells:
    for q in [(r + 1, c), (r, c + 1)]:
        if q[0] <= 9 and q[1] <= 9:
            p = new()
            P[frozenset([(r, c), q])] = p
            comments.append(f"c P {p} = prime({r},{c})+({q[0]},{q[1]})")
            for a in R:
                for b in R:
                    sign = p if (a + b) in PRIMES else -p
                    clauses.append([-x(r, c, a), -x(*q, b), sign])


def Pv(a, b):
    return P[frozenset([a, b])]


# ---------------------------------------------------------------- 4. ray clues: cell = # NON-prime pairs along rays
D = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}
clues = [((3,5), ['up','down']), ((4,2), ['left','down']), ((6,5), ['right']),
         ((7,1), ['up']), ((7,3), ['left','down']), ((8,1), ['up']),
         ((9,5), ['up','left','right']), ((9,6), ['left']), ((9,8), ['left'])]

TRUE = new()
clauses.append([TRUE])
comments.append(f"c TRUE {TRUE}")


def exact_count(lits, cell):
    """Sequential counter with s(i,k) <-> (>= k of the first i lits); cell value v -> exactly v."""
    n = len(lits)
    prev = [TRUE] + [-TRUE] * (n + 1)
    for i, lit in enumerate(lits, 1):
        cur = [TRUE]
        for k in range(1, n + 2):
            if k > i:
                cur.append(-TRUE)
                continue
            s = new()
            a, b = prev[k], prev[k - 1]             # s <-> a or (b and lit)
            clauses.extend([[-a, s], [-b, -lit, s], [-s, a, b], [-s, a, lit]])
            cur.append(s)
        prev = cur
    for v in R:
        if v > n:
            clauses.append([-x(*cell, v)])
        else:
            clauses.append([-x(*cell, v), prev[v]])
            clauses.append([-x(*cell, v), -prev[v + 1]])


for cell, dirs in clues:
    lits = []
    for d in dirs:
        dr, dc = D[d]
        a, b = cell, (cell[0] + dr, cell[1] + dc)
        while 1 <= b[0] <= 9 and 1 <= b[1] <= 9:
            lits.append(-Pv(a, b))               # count NON-prime sums
            a, b = b, (b[0] + dr, b[1] + dc)
    exact_count(lits, cell)

# ---------------------------------------------------------------- 5. prime-edge graph has exactly 2 components
# >= 2: label L per cell, prime edges never cross labels, root A has L=0, root B has L=1.
# <= 2: every cell is reachable from root A or root B through prime edges (<= 80 steps).
L = {cl: new() for cl in cells}
A = {cl: new() for cl in cells}
B = {cl: new() for cl in cells}
for cl in cells:
    comments.append(f"c L/A/B ({cl[0]},{cl[1]}) {L[cl]} {A[cl]} {B[cl]}")

clauses.append([A[cl] for cl in cells])
clauses.append([B[cl] for cl in cells])
for c1, c2 in combinations(cells, 2):
    clauses.append([-A[c1], -A[c2]])
    clauses.append([-B[c1], -B[c2]])
for cl in cells:
    clauses.append([-A[cl], -L[cl]])
    clauses.append([-B[cl], L[cl]])
for key, p in P.items():
    u, w = tuple(key)
    clauses.append([-p, -L[u], L[w]])
    clauses.append([-p, L[u], -L[w]])


def nbrs(r, c):
    for dr, dc in D.values():
        q = (r + dr, c + dc)
        if 1 <= q[0] <= 9 and 1 <= q[1] <= 9:
            yield q


K = 80
reach = {(cl, 0): new() for cl in cells}
for cl in cells:                                   # reach0 -> A or B
    clauses.append([-reach[(cl, 0)], A[cl], B[cl]])
for k in range(1, K + 1):
    for cl in cells:
        rk = new()
        reach[(cl, k)] = rk
        options = [reach[(cl, k - 1)]]
        for q in nbrs(*cl):                        # aux -> reach(q,k-1) and P(q,cl)
            t = new()
            clauses.append([-t, reach[(q, k - 1)]])
            clauses.append([-t, Pv(q, cl)])
            options.append(t)
        clauses.append([-rk] + options)
for cl in cells:
    clauses.append([reach[(cl, K)]])

# ---------------------------------------------------------------- write
with open("now_i_get_to_play.cnf", "w") as f:
    f.write("c now-i-get-to-play.cpp as CNF; x(r,c,v) = 81(r-1)+9(c-1)+v for vars 1..729\n")
    f.write("\n".join(comments) + "\n")
    f.write(f"p cnf {nv} {len(clauses)}\n")
    for cl in clauses:
        f.write(" ".join(map(str, cl)) + " 0\n")
print(f"p cnf {nv} {len(clauses)}")
