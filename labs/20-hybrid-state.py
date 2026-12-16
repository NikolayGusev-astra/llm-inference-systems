from dataclasses import asdict, dataclass, replace
from json import dumps, loads
from math import exp, isfinite, sin, tanh

PREFIX = (2, 5, 1, 4, 3, 6)
TOOL = (7,)
LENGTH = 4
BUDGET = 8  # условные такты после возврата инструмента


@dataclass(frozen=True)
class State:
    kv: tuple = ()
    matrix: tuple = ((0., 0.), (0., 0.))
    tail: float = 0.
    hidden: float = 0.


def restore(blob):
    data = loads(blob)
    if set(data) != set(asdict(State())):
        raise ValueError('incomplete or unknown snapshot fields')
    for key in ('kv', 'matrix'):
        data[key] = tuple(map(tuple, data[key]))
    return State(**data)


def step(s, token):
    x = sin(token + 0.3 * len(s.kv))
    kv = s.kv + ((x, tanh(2 * x)),)
    weights = [exp(x * k) for k, v in kv]
    a = sum(w * v for w, (k, v) in zip(weights, kv)) / sum(weights)

    k = (1., 0.) if token % 2 else (0., 1.)
    v = (1., a)
    alpha, beta = (0.5 if token % 2 else 0.75), 0.5
    rows = []
    for row, target in zip(s.matrix, v):
        u, w = (alpha * z for z in row)
        delta = beta * (target - u * k[0] - w * k[1])
        rows.append((u + delta * k[0], w + delta * k[1]))
    b, c = (u if token % 2 else w for u, w in rows)

    z = b + 0.5 * s.tail
    h = 0.5 * s.hidden + z
    logits = (0.75, h + 0.1 * c, 0.25 * (a + c), -b)
    return State(kv, tuple(rows), b, h), logits


def feed(s, tokens):
    trace = []
    for token in tokens:
        s, logits = step(s, token)
        trace.append(logits)
    return s, trace


def answer(s, inputs):
    s, trace = feed(s, inputs)
    ids = []
    for i in range(LENGTH):
        token = max(range(4), key=trace[-1].__getitem__)
        ids.append(token)
        if i + 1 < LENGTH:
            s, logits = step(s, token)
            trace.append(logits)
    return ids, trace[-LENGTH:]


def error(actual, target):
    delta = [abs(x - y) for x, y in zip(actual, target, strict=True)]
    return max(delta) if all(map(isfinite, delta)) else float('inf')


def main():
    for i in range(len(PREFIX) + 1):
        part = PREFIX[:i]
        state, _ = feed(State(), part)
        saved = restore(dumps(asdict(state)))
        for t in (7, 8, 7):
            if answer(saved, (t,)) != answer(State(), part + (t,)):
                raise AssertionError('resume mismatch')
    expected, ref = answer(State(), PREFIX + TOOL)
    print('continuous', expected)
    cut, _ = feed(State(), PREFIX)
    full = restore(dumps(asdict(cut)))
    if full != cut:
        raise ValueError('snapshot mismatch')
    cases = [
        ('kv_only', State(full.kv), TOOL, 1),
        ('no_matrix', replace(full, matrix=State().matrix), TOOL, 1),
        ('no_tail', replace(full, tail=0.), TOOL, 1),
        ('no_hidden', replace(full, hidden=0.), TOOL, 1),
        ('full', full, TOOL, 2),
        ('replay', State(), PREFIX + TOOL, 0),
    ]
    for name, start, inputs, load in cases:
        ids, _ = answer(start, inputs)
        _, fixed = feed(start, inputs + tuple(expected[:-1]))
        errors = [error(actual, target)
                  for actual, target in zip(fixed[-LENGTH:], ref, strict=True)]
        exact = ids == expected and max(errors) == 0.
        ticks = load + len(inputs) + LENGTH - 1
        ok = exact and ticks <= BUDGET
        print(name, ids, f'first={errors[0]:.6f} max={max(errors):.6f}',
              f'ticks={ticks} exact={exact} ok={ok}')
        if PREFIX == (2, 5, 1, 4, 3, 6) and TOOL == (7,) and exact != (name in ('full', 'replay')):
            raise AssertionError(name)


if __name__ == '__main__':
    main()
