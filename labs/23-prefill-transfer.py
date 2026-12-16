import math
import multiprocessing as mp
import random
import struct
from statistics import median
from time import perf_counter_ns as clock

D, L, N = 8, 2, 96
REPS, LIMIT = 31, 2_000_000  # ns
rng = random.Random(23)


def matrix(rows):
    return [[rng.uniform(-0.5, 0.5) for _ in range(D)] for _ in range(rows)]


emb, pos = matrix(16), matrix(N + 4)
weights = [(matrix(D), matrix(D), matrix(D)) for _ in range(L)]
head = matrix(16)
prefix = [rng.randrange(16) for _ in range(N)]
row = struct.Struct(f'<{2 * D}d')


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def step(cache, token):
    i = len(cache[0])
    x = [a + b for a, b in zip(emb[token], pos[i])]
    for layer, matrices in zip(cache, weights):
        q, k, v = [[dot(x, w) for w in m] for m in matrices]
        layer.append((k, v))
        scores = [dot(q, key) / math.sqrt(D) for key, _ in layer]
        peak = max(scores)
        p = [math.exp(s - peak) for s in scores]
        z = sum(p)
        for j in range(D):
            x[j] += sum(a * val[j] for a, (_, val) in zip(p, layer)) / z
    return x


def rebuild():
    cache = [[] for _ in weights]
    for token in prefix:
        step(cache, token)
    return cache


def resume(cache):
    step(cache, 7)
    x = step(cache, 3)
    answer, trace = [], []
    for i in range(3):
        logits = [dot(x, w) for w in head]
        trace.extend(logits)
        token = max(range(len(logits)), key=logits.__getitem__)
        answer.append(token)
        if i < 2:
            x = step(cache, token)
    return answer, trace


def donor(pipe):
    cache = rebuild()
    pipe.send_bytes(b'ready')
    while pipe.recv_bytes():
        start = clock()
        data = b''.join(row.pack(*k, *v) for layer in cache for k, v in layer)
        pack_ns = clock() - start
        pipe.send_bytes(data)
        pipe.send_bytes(struct.pack('<Q', pack_ns))


def fetch(pipe):
    start = clock()
    pipe.send_bytes(b'get')
    data = pipe.recv_bytes()
    arrived = clock()
    if len(data) != L * N * row.size:
        raise ValueError('size')
    rows = row.iter_unpack(data)
    cache = [[] for _ in weights]
    for layer in cache:
        for _ in range(N):
            pair = next(rows)
            layer.append((pair[:D], pair[D:]))
    ready = clock()
    result = resume(cache)
    end = clock()
    pack, = struct.unpack('<Q', pipe.recv_bytes())
    return result, (pack, arrived - start - pack, ready - arrived,
                    ready - start, end - ready, end - start), cache


def cold():
    start = clock()
    cache = rebuild()
    ready = clock()
    result = resume(cache)
    return result, (ready - start, clock() - start)


def error(a, b):
    if not all(map(math.isfinite, a + b)):
        raise ValueError('nonfinite')
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def experiment(pipe):
    if pipe.recv_bytes() != b'ready':
        raise RuntimeError('startup')
    samples, errors = [], []
    for i in range(REPS + 1):
        if i % 2:
            ref, times = cold()
        got, phases, _ = fetch(pipe)
        if not i % 2:
            ref, times = cold()
        delta = error(ref[1], got[1])
        if ref[0] != got[0] or delta > 1e-12:
            raise ValueError('mismatch')
        if i:
            samples.append(phases + times)
            errors.append(delta)
    _, _, used = fetch(pipe)
    bad = [layer[:N] for layer in used]
    bad[-1] = [(k, (0.0,) * D) for k, v in bad[-1]]
    wrong, trace = resume(bad)
    diff = error(ref[1], trace)
    if diff <= 1e-12:
        raise ValueError('insensitive control')
    print('bytes', L * N * row.size, 'answer', got[0], 'max_error', max(errors))
    print('control', wrong, 'error', diff)
    names = 'pack ipc_rest unpack transfer tail moved prefill cold'.split()
    print('median_us', {k: round(median(v) / 1000, 2)
                        for k, v in zip(names, zip(*samples))})
    print('on_time moved cold', *(sum(r[j] <= LIMIT for r in samples)
                                   for j in (5, 7)), 'of', len(samples))


if __name__ == '__main__':
    ctx = mp.get_context('spawn')
    client, server = ctx.Pipe()
    process = ctx.Process(target=donor, args=(server,))
    process.start()
    server.close()
    try:
        experiment(client)
    finally:
        client.send_bytes(b'')
        client.close()
        process.join()
    if process.exitcode:
        raise RuntimeError(process.exitcode)
