from math import dist, exp, hypot, pi, sqrt
from random import Random
from statistics import mean
from struct import pack, unpack

D, N = 32, 32
rng = Random(21)


def vector():
    return [rng.gauss(0, 1) for _ in range(D)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def record(x, bits):
    if bits == 16:
        return pack('<32e', *x)
    levels = (1 << bits) - 1
    peak = max(map(abs, x))
    indices = [round((a / peak + 1) * levels / 2) for a in x] if peak else [0] * D
    word = sum(i << (bits * j) for j, i in enumerate(indices))
    data = pack('<f', peak) + word.to_bytes(D * bits // 8, 'little')
    return data + bytes(-len(data) % 8)


def decode(data, bits):
    if bits == 16:
        return unpack('<32e', data)
    peak, = unpack('<f', data[:4])
    word = int.from_bytes(data[4:], 'little')
    if peak == 0:
        if word:
            raise ValueError('invalid zero record')
        return [0.] * D
    mask = (1 << bits) - 1
    return [peak * (2 * ((word >> (bits * j)) & mask) / mask - 1)
            for j in range(D)]


def attention(q, keys, values):
    scores = [dot(q, k) / sqrt(D) for k in keys]
    top = max(scores)
    weights = [exp(t - top) for t in scores]
    total = sum(weights)
    return [dot(weights, col) / total for col in zip(*values)]


def probe(q, k, base):
    # Отдельный опыт: оценка поправки, без упаковки и округления нормы.
    r = [a - b for a, b in zip(k, base)]
    gen = Random(22)
    errors = []
    for _ in range(512):
        acc = 0.0
        for _ in range(D):
            row = [gen.gauss(0, 1) for _ in range(D)]
            acc += dot(row, q) * (1 if dot(row, r) >= 0 else -1)
        errors.append(sqrt(pi / 2) * hypot(*r) * acc / D - dot(q, r))
    print(f'base={-dot(q, r):.4f} mean={mean(errors):.4f}',
          f'rmse={sqrt(mean(e * e for e in errors)):.4f}')


def main():
    keys, values = [[decode(record(vector(), 16), 16) for _ in range(N)]
                    for _ in range(2)]
    queries = [vector() for _ in range(24)]
    readout = [vector() for _ in range(4)]

    def token(y):
        return max(range(len(readout)), key=lambda i: dot(y, readout[i]))

    refs = [attention(q, keys, values) for q in queries]
    probe(queries[0], keys[0], decode(record(keys[0], 2), 2))
    print('K V bytes extra mseK mseV dotRMSE maxRel flips ms pass')
    for bk, bv in [(16, 16), (2, 2), (3, 3), (4, 3), (3, 4), (4, 4),
                   (5, 5), (6, 6), (3, 16), (16, 3)]:
        blob = pack('<4sIII', b'KV01', N, bk, bv)
        for rows, b in [(keys, bk), (values, bv)]:
            blob += b''.join(record(x, b) for x in rows)
        tag, n, kb, vb = unpack('<4sIII', blob[:16])
        assert tag == b'KV01' and n == N
        pos = 16
        restored = []
        for b in (kb, vb):
            stride = 64 if b == 16 else 8 * ((4 + D * b // 8 + 7) // 8)
            restored.append([decode(blob[j:j + stride], b)
                             for j in range(pos, pos + n * stride, stride)])
            pos += n * stride
        assert pos == len(blob)
        ks, vs = restored
        mk, mv = [mean(dist(a, b)**2 / D for a, b in zip(x, y))
                  for x, y in [(keys, ks), (values, vs)]]
        ip = sqrt(mean((dot(q, a) - dot(q, b))**2
                       for q in queries for a, b in zip(keys, ks)))
        out = [attention(q, ks, vs) for q in queries]
        worst = max(dist(a, b) / max(hypot(*a), 1e-12)
                    for a, b in zip(refs, out))
        flips = sum(token(a) != token(b) for a, b in zip(refs, out))
        extra = len(blob) - N * D * (bk + bv) // 8
        ms = 2 + len(blob) / 512  # Условная модель срока.
        ok = not flips and worst <= 0.30 and ms <= 6
        print(bk, bv, len(blob), extra, f'{mk:.4f} {mv:.4f} {ip:.4f}',
              f'{worst:.4f}', flips, f'{ms:.3f}', ok)


if __name__ == '__main__':
    main()
