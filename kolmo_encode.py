"""Build kolmo_solution.py: packs as many leading lines of kolmogi.txt as fit in 65536 chars.

Each value's float64 bit pattern is split into (bin, offset); bins are entropy-coded
with big-integer rANS, offsets stored uniformly. The rANS state of each block is written
as base-1090560 digits, one Unicode character per digit (~20 bits/char).
"""
import numpy as np

LIMIT = 65536
SH = 49            # bin width in bit-pattern space = 2**SH
MB = 14            # rANS total frequency = 2**MB
K = 3000           # chars per block
B = 0xA400 + 0x100000
L = int(np.float64(.25).view(np.int64))

vals = np.loadtxt('kolmogi.txt')
idx = [int(v) - L for v in vals.view(np.int64)]


def ch(d):
    return chr(d + 0x3400) if d < 0xA400 else chr(d + 0x3400 + 0x2800)


def model(n):
    b = np.array([i >> SH for i in idx[:n]])
    cnt = np.bincount(b)
    M = 1 << MB
    f = np.maximum(np.round(cnt / cnt.sum() * M), cnt > 0).astype(int)
    f[np.argmax(f)] += M - f.sum()
    return [int(v) for v in f]


def encode_block(vs, F, Q, M):
    x = 1
    for i in reversed(vs):
        b, u = i >> SH, i & ((1 << SH) - 1)
        x = x * (1 << SH) + u
        f = F[b]
        x = (x // f) * M + Q[b] + x % f
    return x


def digits(x, k):
    out = []
    for _ in range(k):
        x, d = divmod(x, B)
        out.append(ch(d))
    assert x == 0
    return ''.join(reversed(out))


TEMPLATE = r'''import struct
S='%s'
F=[ord(c)-13312 for c in '%s']
T=[];Q=[]
for b,f in enumerate(F):Q+=[len(T)];T+=[b]*f
o=[]
for i in range(0,len(S),%d):
 x=0
 for c in S[i:i+%d]:d=(ord(c)-13312)%%1114112;x=x*%d+d-(d>41983)*10240
 while x>1:q,r=divmod(x,%d);b=T[r];x,u=divmod(F[b]*q+r-Q[b],%d);o+=struct.unpack('d',struct.pack('q',%d+(b<<%d)+u))
print('\n'.join('%%.18e'%%v for v in o+[.8]*(100000-len(o))))
'''


def build(n_fit):
    F = model(n_fit)
    M = 1 << MB
    Q = [sum(F[:b]) for b in range(len(F))]
    table = ''.join(chr(f + 13312) for f in F)
    overhead = len(TEMPLATE % ('', table, K, K, B, M, 1 << SH, L, SH))
    budget = LIMIT - overhead
    data, j = [], 0
    while budget > 0 and j < len(idx):
        k = min(K, budget)
        cap = B ** k
        # grow n until the block overflows
        n = 1
        while j + n <= len(idx) and all(F[i >> SH] if (i >> SH) < len(F) else 0 for i in idx[j:j + n]) \
                and encode_block(idx[j:j + n], F, Q, M) < cap:
            n += max(1, (n // 50))
        # back off to the exact max
        while n > 0 and not (j + n <= len(idx) and all((i >> SH) < len(F) and F[i >> SH] for i in idx[j:j + n])
                             and encode_block(idx[j:j + n], F, Q, M) < cap):
            n -= 1
        if n == 0:
            break
        data.append(digits(encode_block(idx[j:j + n], F, Q, M), k))
        j += n
        budget -= k
    src = TEMPLATE % (''.join(data), table, K, K, B, M, 1 << SH, L, SH)
    return src, j


n_fit = 24700
for _ in range(3):
    src, n = build(n_fit)
    print('fit on', n_fit, '-> encoded', n, 'chars', len(src))
    n_fit = n
open('kolmo_solution.py', 'w', encoding='utf-8').write(src)
