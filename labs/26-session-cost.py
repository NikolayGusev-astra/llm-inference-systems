# Учебные секунды: подготовка, один ход, сохранённые условия.
required = {'проверить итог', 'не публиковать'}
plans = {
    'продолжить': (0, 9, required),
    'сжать': (12, 5, required),
    'передать': (25, 3, required),
    'короткая записка': (1, 1, {'проверить итог'}),
}


def compare(turns, reread=0):
    if turns < 1 or reread < 0:
        raise ValueError('проверь число ходов и задержку')
    costs = {}
    for name, (setup, step, kept) in plans.items():
        if required <= kept:
            extra = reread if name == 'передать' else 0
            costs[name] = setup + turns * step + extra
    return costs, [k for k in costs if costs[k] == min(costs.values())]


for n in (2, 3, 5, 8):
    costs, winners = compare(n)
    print(n, *costs.values(), '/'.join(winners))
assert compare(3)[1] == ['продолжить', 'сжать']
assert compare(8, reread=4)[1] == ['сжать']
assert 'короткая записка' not in compare(8)[0]
