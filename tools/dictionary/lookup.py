"""Эталонный поиск «ввод игрока → физика». Это спецификация для кода игры (Rust):
повторить шаги в том же порядке.

    .venv/bin/python -I lookup.py свинцовенький "очень горячий" заледеневший квыбрый

Шаги:
 1. Нормализация: нижний регистр, ё→е, только буквы, дефис и пробелы.
    Только кириллица — иначе «не знаю» (английский, китайский, цифры отсекаются сразу).
 2. Служебные слова: «очень / супер / слишком / ультра / мега / сильно» — усилитель ×1.5
    (отклонение от нейтрали), «как / будто / словно» — выкинуть.
    «не X» — пока «не знаю» (решение по дизайну: можно отражать относительно нейтрали).
 3. Словарь (words.json) — точное совпадение.
 4. Срезка: приставки (за-, об-, о-, рас-, раз-, по-, при-, пере-, под-, на-) и суффиксы
    (уменьшительные ×0.8, «-ющий/-ейший» ×1.2, «-оватый» ×0.6, причастия ×1), затем укорачиваем
    основу до 3 букв и пробуем окончания (-ый, -ий, -ой, -овый, -ный, -а, ...) — первое найденное в словаре.
 5. Известное НЕфизическое слово (not_physical.txt; само слово или после той же срезки, что в шаге 4:
    «грустненькая» → «грустный») — сразу «не знаю». Иначе «грустный» исправился бы в «грузный».
 6. Нейросеть по буквам (char_model.json) — только если корень знакомый и p(физично) ≥ 0.5.
 7. Опечатка — последней: расстояние Левенштейна 1 (5–9 букв) или 2 (от 10 букв).
 8. Иначе — «такого слова в учебнике нет» (и чернила не тратятся).
"""

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent.parent / "assets"
sys.path.insert(0, str(HERE.parent / "ai"))
from levels import decode, encode  # noqa: E402

NEUTRAL = [1.0, 0.5, 20.0, 0.1, 1.0, 1.0]
INTENSIFIERS = {"очень", "супер", "слишком", "ультра", "мега", "сильно"}
FILLERS = {"как", "будто", "словно"}
CYR = re.compile(r"^[а-я\- ]+$")

PREFIXES = ["пере", "при", "под", "рас", "раз", "обо", "об", "за", "по", "на", "о"]
# (регулярка на конец слова, множитель силы)
SUFFIXES = [
    (r"(еньк|оньк)(ий|ая|ое|ие|ого|ой|ую|им|ом|их|ими|ем|ее)$", 0.8),
    (r"(ющ|ущ|ящ|ащ)(ий|ая|ое|ие|его|ей|ую|им|ем|их|ими|ее)$", 1.2),
    (r"(ейш|айш)(ий|ая|ое|ие|его|ей|ую|им|ем|их|ими|ее)$", 1.2),
    (r"(оват|еват)(ый|ая|ое|ые|ого|ой|ую|ым|ом|ых|ыми)$", 0.6),
    (r"(вш|ш)(ий|ая|ое|ие|его|ей|ую|им|ем|их|ими|ее)$", 1.0),     # причастия: заледеневший
    (r"(енн|нн|т)(ый|ая|ое|ые|ого|ой|ую|ым|ом|ых|ыми)$", 1.0),     # причастия: замороженный
    (r"(ист|ит|оват)(ый|ая|ое|ые|ого|ой|ую|ым|ом|ых|ыми)$", 0.9),  # резинистый
    (r"(ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ую|юю|ым|им|ом|ем|ых|их|ыми|ими)$", 1.0),
]
ENDINGS = ["ый", "ий", "ой", "овый", "евый", "ный", "яной", "а", "я", "ь", ""]


def normalize(text: str) -> str:
    t = text.strip().lower().replace("ё", "е")
    return re.sub(r"[^а-я\- ]", "", t)


def scale(values, k):
    """Усилить/ослабить отклонение от нейтрали в шкале 0..1."""
    x = encode(values)
    n = encode(NEUTRAL)
    return decode([min(1, max(0, a + (b - a) * k)) for a, b in zip(n, x)])


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Lookup:
    def __init__(self):
        self.words = json.loads((ASSETS / "words.json").read_text(encoding="utf-8"))
        self.by_len = {}
        for w in self.words:
            self.by_len.setdefault(len(w), []).append(w)
        sys.path.insert(0, str(HERE))
        from eval_gold import Char
        np_path = ASSETS / "not_physical.txt"
        self.not_phys = set(np_path.read_text(encoding="utf-8").split()) if np_path.exists() else set()
        cm = ASSETS / "char_model.json"
        self.char = Char(cm) if cm.exists() else None

    def strip(self, w, table=None):
        """Шаг 4: срезать приставку/суффикс и найти основу в словаре (или в другом наборе слов)."""
        table = self.words if table is None else table
        heads = [w] + [w[len(p):] for p in PREFIXES if w.startswith(p) and len(w) - len(p) >= 4]
        for h in heads:
            for pattern, k in SUFFIXES:
                m = re.search(pattern, h)
                if not m:
                    continue
                stem = h[:m.start()]
                for cut in range(0, 4):
                    s = stem[:len(stem) - cut] if cut else stem
                    if len(s) < 3:
                        break
                    for e in ENDINGS:
                        cand = s + e
                        if cand != w and cand in table and len(cand) >= 3:
                            return cand, k
        return None

    def fuzzy(self, w):
        n = len(w)
        if n < 5:
            return None
        lim = 1 if n < 10 else 2
        best = None
        for L in range(n - lim, n + lim + 1):
            for cand in self.by_len.get(L, []):
                d = levenshtein(w, cand)
                if d <= lim and (best is None or d < best[0]):
                    best = (d, cand)
        return best[1] if best else None

    def __call__(self, text):
        """-> (значения или None, откуда взялось)."""
        t = normalize(text)
        if not t or not CYR.match(t):
            return None, "не кириллица"
        boost, word = 1.0, None
        tokens = t.split()
        if "не" in tokens:
            return None, "«не X» — по дизайну"
        for tok in tokens:
            if tok in INTENSIFIERS:
                boost *= 1.5
            elif tok not in FILLERS:
                word = tok
        if word is None:
            return None, "пусто"

        def out(vals, src):
            return (scale(vals, boost) if boost != 1 else vals), src

        if word in self.words:
            return out(self.words[word], "словарь")
        st = self.strip(word)
        if st:
            base, k = st
            return out(scale(self.words[base], k), f"срезка → {base} ×{k}")
        if word in self.not_phys or self.strip(word, self.not_phys):
            return None, "известное нефизическое"
        if self.char is not None:
            lv = self.char(word)
            if lv is not None:
                return out(decode([x / 9 for x in lv]), "нейросеть")
        fz = self.fuzzy(word)
        if fz:
            return out(self.words[fz], f"опечатка → {fz}")
        return None, "не знаю"


def fmt(v):
    if v is None:
        return "—"
    names = ["масса", "трение", "темп", "упруг", "грав", "размер"]
    diff = [f"{n} {x:g}" for n, x, z in zip(names, v, NEUTRAL) if not math.isclose(x, z, rel_tol=0.05, abs_tol=0.02)]
    return ", ".join(diff) or "без изменений"


if __name__ == "__main__":
    lk = Lookup()
    for arg in sys.argv[1:]:
        v, src = lk(arg)
        print(f"{arg:22} [{src}] {fmt(v)}")
