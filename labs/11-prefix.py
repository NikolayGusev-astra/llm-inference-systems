def audit(old, new, used, block=4):
    if block <= 0:
        raise ValueError('размер блока')
    common = 0
    for a, b in zip(old, new):
        if a != b:
            break
        common += 1
    limit = common // block * block
    if not 0 <= used <= limit or used % block:
        raise ValueError('проверь источник попадания и единицы счётчика')
    return common, limit, limit - used, len(new) - used


history = list(range(12))
for pos, used in [(1, 0), (10, 8), (10, 4)]:
    request = history + [40, 41]
    request[pos] = 90
    print(audit(history, request, used))
