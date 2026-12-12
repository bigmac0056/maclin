"""Перевод физических параметров в уровни 0–9 и обратно.

Модель выдаёт 6 цифр — это 6 коротких токенов вместо длинного JSON, поэтому быстро.
Ту же таблицу нужно повторить в коде игры (функция from_levels).
"""

import math

SYSTEM = "Физика слова: масса трение температура упругость гравитация размер (0-9)"


def _lin(x, lo, hi):
    return (x - lo) / (hi - lo)


def to_levels(v) -> str:
    m, f, t, b, g, s = v
    lv = [
        # масса: логарифмическая шкала 0.05..10 (1 → 5)
        _lin(math.log(m), math.log(0.05), math.log(10)),
        _lin(f, 0, 1),
        # температура: −100..20 → 0..3, 20..1000 → 3..9
        _lin(t, -100, 20) * 3 / 9 if t <= 20 else (3 + _lin(t, 20, 1000) * 6) / 9,
        _lin(b, 0, 1),
        _lin(g, -1, 1),
        # размер: логарифмическая шкала 0.25..4 (1 → 4.5)
        _lin(math.log(s), math.log(0.25), math.log(4)),
    ]
    return " ".join(str(min(9, max(0, round(x * 9)))) for x in lv)


def from_levels(text: str):
    """'5 4 3 1 9 4' -> [масса, трение, температура, упругость, гравитация, размер] или None для '?'."""
    parts = text.split()
    if len(parts) != 6:
        return None
    m, f, t, b, g, s = (int(p) / 9 for p in parts)
    return [
        round(math.exp(math.log(0.05) + m * (math.log(10) - math.log(0.05))), 2),
        round(f, 2),
        round(-100 + t * 9 / 3 * 120 if t <= 3 / 9 else 20 + (t * 9 - 3) / 6 * 980, 1),
        round(b, 2),
        round(-1 + g * 2, 2),
        round(math.exp(math.log(0.25) + s * (math.log(4) - math.log(0.25))), 2),
    ]


if __name__ == "__main__":
    for v in ([1, 0.5, 20, 0.1, 1, 1], [10, 0.5, 20, 0.1, 1, 1], [1, 0, -100, 0.1, 1, 1],
              [1, 0.5, 1000, 0.1, 1, 1], [0.05, 0.5, 20, 0.1, -1, 0.25]):
        lv = to_levels(v)
        print(v, "->", lv, "->", from_levels(lv))


def encode(v):
    """Физические значения -> непрерывные координаты 0..1 (та же шкала, что уровни, без округления)."""
    m, f, t, b, g, s = v
    return [
        _lin(math.log(m), math.log(0.05), math.log(10)),
        _lin(f, 0, 1),
        _lin(t, -100, 20) * 3 / 9 if t <= 20 else (3 + _lin(t, 20, 1000) * 6) / 9,
        _lin(b, 0, 1),
        _lin(g, -1, 1),
        _lin(math.log(s), math.log(0.25), math.log(4)),
    ]


def decode(x):
    """Обратно: координаты 0..1 -> физические значения."""
    m, f, t, b, g, s = (min(1.0, max(0.0, v)) for v in x)
    return [
        round(math.exp(math.log(0.05) + m * (math.log(10) - math.log(0.05))), 3),
        round(f, 3),
        round(-100 + t * 9 / 3 * 120 if t <= 3 / 9 else 20 + (t * 9 - 3) / 6 * 980, 1),
        round(b, 3),
        round(-1 + g * 2, 3),
        round(math.exp(math.log(0.25) + s * (math.log(4) - math.log(0.25))), 3),
    ]
