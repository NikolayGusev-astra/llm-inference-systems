from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    name: str
    arrival: int
    pause: int
    due: int
    x: int


def run(jobs, policy, corrupt=None):
    pending = [(j.arrival, j, None) for j in jobs]
    now = hits = passed = 0
    saved = None
    trace, results = [], []
    while pending:
        now = max(now, min(t for t, _, _ in pending))
        ready = [e for e in pending if e[0] <= now]

        def warm(j):
            return saved is not None and saved[0] == j.name

        def rank(event):
            t, j, reply = event
            if reply is None:
                left = 2 + j.pause + 1
            else:
                left = 1 if warm(j) else 4
            score = {"fifo": 0, "reuse": -int(warm(j)),
                     "due": j.due, "slack": j.due - now - left}
            return score[policy], t, j.name

        event = min(ready, key=rank)
        pending.remove(event)
        _, j, reply = event
        if reply is None:
            trace.append(f"{now}:{j.name}+")
            now += 2
            saved = (j.name, 2 * j.x)
            pending.append((now + j.pause, j, j.x + 1))
            continue

        hit = warm(j)
        hits += hit
        trace.append(f"{now}:{j.name}{'H' if hit else 'M'}")
        now += 1 if hit else 4
        if hit:
            _, prefix = saved
            saved = None
        else:
            prefix = j.x + j.x
        answer = prefix + reply + int(j.name == corrupt)
        valid = answer == 3 * j.x + 1
        passed += valid and now <= j.due
        status = "bad" if not valid else "late" if now > j.due else "ok"
        results.append(f"{j.name}@{now}:{status}")
    return passed, hits, " ".join(trace), " ".join(results)


if __name__ == "__main__":
    for b, c in [(17, 17), (14, 18)]:
        jobs = [Job("A", 0, 3, 9, 2), Job("B", 1, 1, b, 3),
                Job("C", 5, 5, c, 4)]
        print(f"B={b} C={c}")
        for policy in ("fifo", "reuse", "due", "slack"):
            count, hits, trace, results = run(jobs, policy)
            print(f"{policy}: {count}/{len(jobs)} hits={hits} | {trace} | {results}")
    print("fault:", run(jobs, "fifo", corrupt="A"))
