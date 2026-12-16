from math import exp, isfinite, sqrt, tanh

PREFIX = (0, 1, 2, 1)
TOOL = 3
DEPTH = 3
LIMIT = 54
EPS = 1e-12
E = ((1., .2), (-.6, .8), (.2, -1.), (-.4, -.6))
Q = ((.7, -.2), (.3, .9))
K = ((.8, .4), (-.3, .6))
V = ((.5, -.8), (.7, .3))
F = ((.4, .2), (-.5, .6))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def project(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def pair(x):
    return project(K, x), project(V, x)


def block(x, history):
    q = project(Q, x)
    scores = [dot(q, k) / sqrt(2) for k, v in history]
    peak = max(scores)
    weights = [exp(s - peak) for s in scores]
    total = sum(weights)
    context = tuple(sum(w * v[j] for w, (_, v) in zip(weights, history))
                    / total for j in range(2))
    y = tuple(a + b for a, b in zip(x, context))
    return tuple(a + tanh(b) for a, b in zip(y, project(F, y)))


def unrolled(tokens):
    row = [E[t] for t in tokens]
    layers = []
    for _ in range(DEPTH):
        kv = [pair(x) for x in row]
        layers.append(kv)
        row = [block(x, kv[:i + 1]) for i, x in enumerate(row)]
    return layers, project(E, row[-1])


def step(token, cache):
    x = E[token]
    work = 0
    for history in cache:
        history.append(pair(x))
        work += len(history)
        x = block(x, history)
    return project(E, x), work


def restore(cache, broken):
    slots = {}
    for visit, history in enumerate(cache):
        slots[0 if broken else visit] = history.copy()
    return [slots[0 if broken else i].copy() for i in range(DEPTH)]


def choose(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def trial(saved, broken, limit):
    cache = restore(saved, broken)
    tokens = list(PREFIX)
    token = TOOL
    work = 0
    errors, answer, expected = [], [], []
    state_ok = cache == saved
    for _ in range(3):
        tokens.append(token)
        layers, ref = unrolled(tokens)
        scores, cost = step(token, cache)
        work += cost
        state_ok = state_ok and cache == layers
        delta = [abs(a - b) for a, b in zip(scores, ref, strict=True)]
        errors.append(max(delta) if all(map(isfinite, delta)) else float("inf"))
        expected.append(choose(ref))
        answer.append(choose(scores))
        token = choose(ref)  # одинаковый следующий вход для обеих ветвей
    close = all(isfinite(e) and e <= EPS for e in errors)
    accepted = state_ok and close and answer == expected and work <= limit
    print(f"broken={broken} state={state_ok} answer={answer} "
          f"errors={[format(e, '.6g') for e in errors]} "
          f"work={work}/{limit} accepted={accepted}")
    return state_ok, close, accepted


def main():
    cache = [[] for _ in range(DEPTH)]
    for token in PREFIX:
        step(token, cache)
    saved, _ = unrolled(PREFIX)
    if cache != saved:
        raise AssertionError("prefix mismatch")
    cases = [(False, LIMIT, (True, True, True)),
             (True, LIMIT, (False, False, False)),
             (False, LIMIT - 1, (True, True, False))]
    for broken, limit, expected in cases:
        if trial(cache, broken, limit) != expected or cache != saved:
            raise AssertionError("unexpected result or modified prefix")


if __name__ == "__main__":
    main()
