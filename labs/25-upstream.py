import cProfile
import sys
from itertools import product
from statistics import median
from time import perf_counter_ns

V, STEPS, PAIRS = 2048, 8, 40
LIMIT = 2_000_000  # нс после возврата инструмента
W = ((49, 0), (0, 49)) + tuple(
    (i * 37 % 49 - 24, i * 53 % 47 - 23) for i in range(V - 2)
)


def advance(state, token):
    x, y = state
    return (3*x + 5*y + token) % 31, (7*x - 2*y + 3*token) % 29


def project(state):
    x, y = state
    return tuple(a*x + b*y for a, b in W)


def reference(scores):
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[0]


def candidate(scores):
    return scores.index(max(scores))


def broken(scores):
    return max(range(len(scores)), key=lambda i: (scores[i], i))


def resume(pick, saved, tool):
    state = advance(saved, tool)
    tokens = []
    for _ in range(STEPS):
        token = pick(project(state))
        tokens.append(token)
        state = advance(state, token)
    return tuple(tokens), state


def profile():
    p = cProfile.Profile()
    p.enable()
    for _ in range(20):
        resume(reference, (3, 5), 11)
    p.disable()
    for row in p.getstats():
        name = getattr(row.code, 'co_name', '')
        if name in ('reference', 'project', 'resume'):
            print(name, row.callcount, f'{row.totaltime*1000:.3f} ms inclusive')


CASES = (((3, 5), 11), ((0, 0), 0))


def oracle(saved, tool):
    state = advance(saved, tool)
    tokens = []
    for _ in range(STEPS):
        x, y = state
        token = int(y > x)
        tokens.append(token)
        state = advance(state, token)
    return tuple(tokens), state


GOLD = tuple(oracle(*case) for case in CASES)


def check():
    count = 0
    for n in range(1, 8):
        for scores in product((-1, 0, 1), repeat=n):
            if candidate(scores) != reference(scores):
                raise AssertionError(scores)
            count += 1
    ties = 0
    for state in product(range(31), range(29)):
        scores = project(state)
        i = reference(scores)
        ties += scores.count(scores[i]) > 1
        if candidate(scores) != i:
            raise AssertionError(state)
    for case, gold in zip(CASES, GOLD, strict=True):
        for pick in (reference, candidate):
            if resume(pick, *case) != gold:
                raise AssertionError((pick, case))
    bad = resume(broken, *CASES[1])
    if bad == GOLD[1] or bad[0][0] != V - 1:
        raise AssertionError('negative control')
    if ties != 29:
        raise AssertionError(ties)
    print('vectors', count, 'states', 31*29, 'ties', ties, 'rejected first', bad[0][0])


def measure(label, task, gold, limit=None):
    funcs = (reference, candidate)
    samples = [[], []]
    for _ in range(5):
        for pick in funcs:
            task(pick)
    for k in range(PAIRS):
        for j in ((0, 1) if k % 2 == 0 else (1, 0)):
            start = perf_counter_ns()
            result = task(funcs[j])
            valid = result == gold
            elapsed = perf_counter_ns() - start
            if not valid:
                raise AssertionError((label, k, j, result))
            samples[j].append(elapsed)
    for pick, times in zip(funcs, samples):
        ok = '' if limit is None else f' on_time={sum(t <= limit for t in times)}/{PAIRS}'
        print(label, pick.__name__, 'us min/median/max',
              *(round(t/1000, 2) for t in (min(times), median(times), max(times))), ok)
    delta = [a-b for a, b in zip(*samples)]
    print('median saved us', median(delta)/1000, 'wins', sum(d > 0 for d in delta))


def main():
    print(sys.implementation.name, sys.version.split()[0])
    profile()
    check()
    scores = project(advance(*CASES[0]))
    measure('pick', lambda f: f(scores), GOLD[0][0][0])
    for case, gold in zip(CASES, GOLD):
        measure(case, lambda f: resume(f, *case), gold, LIMIT)


if __name__ == '__main__':
    main()
