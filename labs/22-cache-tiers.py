from collections import Counter
from math import exp

PREFIX = {"A": (1, 2, 1), "B": (2, 3, 2), "C": (3, 1, 3)}
HOME = {"A": "NET", "B": "SSD", "C": "RAM"}
# (запуск в тактах, байт за такт), включая последний переход
PATH = {"GPU": (), "RAM": ((1, 96),),
        "SSD": ((1, 32), (1, 96)), "NET": ((2, 16), (1, 96))}
BLOCK = 3 * 2 * 2 * 8
TAIL, LIMIT = 2, 6
TRACES = ("AABBBCCA", "ABCABCAB")


def cost(source):
    return sum(start + (BLOCK + rate - 1) // rate
               for start, rate in PATH[source])


def project(token):
    x, y = token / 4, 1 - token / 4
    return ((x + y / 2, y - x / 2), (x - y / 3, y + x / 3))


def resume(block, tool):
    q, value = project(tool)
    rows = block + ((q, value),)
    weights = [exp(sum(a * b for a, b in zip(q, k))) for k, _ in rows]
    h = [sum(w * v[j] for w, (_, v) in zip(weights, rows)) / sum(weights)
         for j in range(2)]
    scores = (h[0], h[1], 0.6 * (h[0] + h[1]))
    return scores, scores.index(max(scores))


def replay(trace, policy, limit=LIMIT):
    store = {HOME[k]: tuple(map(project, seq)) for k, seq in PREFIX.items()}
    hot = None
    hits = Counter()
    total = valid = accepted = 0
    visits = Counter()
    for key in trace:
        visits[key] += 1
        tool = visits[key]
        if hot is not None and hot[0] == key:
            source, block = "GPU", hot[1]
        else:
            source = HOME[key]
            block = store[source]
        hits[source] += 1
        delay = cost(source) + TAIL
        total += delay
        reference = tuple(map(project, PREFIX[key]))
        ok = block == reference and resume(block, tool) == resume(reference, tool)
        valid += ok
        accepted += ok and delay <= limit
        if not ok:
            raise ValueError(f"bad continuation: {key} from {source}")
        if (policy == "last" or hot is None
                or cost(HOME[key]) > cost(HOME[hot[0]])):
            hot = key, block
    return [hits[s] for s in PATH], total, valid, accepted


if __name__ == "__main__":
    assert Counter(TRACES[0]) == Counter(TRACES[1])
    print("return", {s: cost(s) for s in PATH})
    print("trace policy [GPU RAM SSD NET] ticks valid accepted")
    for trace in TRACES:
        for policy in ("last", "cost"):
            print(trace, policy, *replay(trace, policy))
