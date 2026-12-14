"""One closed cohort of requests. Offline, Python 3.9+, no model required."""
import json
import math
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def measure(ids, rows, limit_s):
    require(ids and len(ids) == len(set(ids)), 'empty or duplicate manifest')
    require(number(limit_s) and limit_s > 0, 'bad deadline')
    require(len(rows) == len(ids) and {r['id'] for r in rows} == set(ids),
            'missing, repeated or unexpected ID')
    visible, events, rates = [], [], []
    valid = within = complete = generated = 0
    fresh = []
    for r in rows:
        start, first, end = r['start'], r['first'], r['end']
        require(number(start) and number(end) and end > start, 'bad interval')
        events.extend([(start, 1), (end, -1)])
        if first is not None:
            require(number(first) and start <= first <= end, 'bad first content')
            visible.append(first - start)
        n, cached = r['prompt'], r['cached']
        require(type(n) is int and n > 0, 'bad prompt')
        require(cached is None or (type(cached) is int and 0 <= cached <= n),
                'bad cache count')
        if cached is not None:
            fresh.append(n - cached)
        count = r['output']
        require(type(count) is int and count >= 0, 'bad visible token count')
        require((first is None) == (count == 0), 'content mismatch')
        generated += count
        if count > 1 and end > first:
            rates.append((count - 1) / (end - first))
        require(type(r['passed']) is bool, 'missing grade')
        require(r['finish'] in ('stop', 'length', 'timeout', 'error'), 'unknown end')
        if r['finish'] == 'stop' and count:
            complete += 1
            if r['passed']:
                valid += 1
                within += end - start <= limit_s
    wall = max(r['end'] for r in rows) - min(r['start'] for r in rows)
    active = peak = 0
    for _, delta in sorted(events):  # end before start at an equal timestamp
        active += delta
        peak = max(peak, active)
    return dict(attempts=len(ids), completed=complete, correct=valid, on_time=within,
                wall_s=wall, peak=peak,
                mean_active=sum(r['end'] - r['start'] for r in rows) / wall,
                visible=len(visible),
                p95_first_s=sorted(visible)[math.ceil(.95 * len(visible))-1] if visible else None,
                fresh_tokens=sum(fresh) if len(fresh) == len(rows) else None,
                visible_tokens_s=generated / wall, stream_rates=rates,
                correct_min=60 * valid / wall, on_time_min=60 * within / wall)


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as f:
        print(json.dumps(measure(**json.load(f)), indent=2, allow_nan=False))
