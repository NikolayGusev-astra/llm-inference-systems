# Имя, общее начало в токенах, взято из кэша, очередь в мс,
# время от отправки до порций текста в мс, правильность ответа.
rows = [
    ('A', 96, 96, 800, [900, 920, 940], True),
    ('B',  7,  0,   0, [900, 920, 940], True),
    ('C', 96, 32,   0, [900, 920, 940], True),
    ('D', 96, 96,   0, [100, 120, 940], True),
    ('E', 96, 96,   0, [100], True),
    ('F', 96, 96,   0, [100, 120, 140], False),
]


def inspect(row):
    name, common, used, queue, times, correct = row
    limit = common // 16 * 16
    if not (0 <= used <= limit and used % 16 == 0 and 0 <= common <= 96):
        raise ValueError(name)
    if not times or not 0 <= queue <= times[0] or times != sorted(times):
        raise ValueError(name)
    gap = max((b - a for a, b in zip(times, times[1:])), default=None)
    flags = []
    if not correct:
        flags.append('ошибка ответа')
    if queue > 300:
        flags.append('очередь')
    if limit < 96:
        flags.append('изменилось начало')
    if used < limit:
        flags.append('проверить восстановление')
    if gap is None:
        flags.append('интервал неизвестен')
    elif gap > 200:
        flags.append('пауза')
    if times[0] > 600:
        flags.append('поздний старт')
    return gap, flags


for row in rows:
    gap, flags = inspect(row)
    print(row[0], gap, ', '.join(flags))
assert inspect(rows[4])[0] is None
assert inspect(rows[5])[1] == ['ошибка ответа']
assert inspect(('G', 64, 32, 400, [500, 800], True))[1] == [
    'очередь', 'изменилось начало', 'проверить восстановление', 'пауза']
