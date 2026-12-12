"""Эталонный поиск «ввод игрока → физика» (версия 2). Rust-модуль tools/lookup-rs повторяет его
шаг в шаг; parity.py проверяет, что ответы совпадают.

    .venv/bin/python -I lookup.py свинцовенький "очень горячий" заледеневший квыбрый

Шаги:
 1. Нормализация: нижний регистр, ё→е, оставить только а–я, дефис и пробел.
    Пусто или длиннее 40 букв — «не знаю».
 2. Служебные слова: «очень/супер/слишком/ультра/мега/сильно» — усилитель ×1.5 к отклонению
    от нейтрали; «как/будто/словно» — выкинуть; «не» — пока «не знаю» (дизайн не решён).
    Берётся последнее значимое слово.
 3. Точное совпадение: словарь → физика; список нефизических → «не знаю».
 4. Лёгкая срезка: (приставка?) + основа + суффикс + окончание → основа + словарное окончание.
    Приставку срезаем, только если остаток после срезки суффикса — настоящее слово из списков
    (иначе «огненный» → «гненн…»). Первое совпадение: в словаре — физика ×множитель суффикса,
    в нефизических — «не знаю».
 5. Опечатка: Левенштейн 1 (5–9 букв) или 2 (от 10) по словарю И нефизическим; ближайшее
    нефизическое — «не знаю» (иначе «грустный» стал бы «грузным»).
 6. Нейросеть по буквам: знакомый корень и p(физично) ≥ 0.5.
 7. Глубокая срезка: укоротить основу на 1–3 буквы (основа не короче 5) и снова в словарь.
 8. Иначе — «такого слова в учебнике нет» (чернила не тратятся).
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent.parent / "assets"

NEUTRAL = [1.0, 0.5, 20.0, 0.1, 1.0, 1.0]
MAX_LEN = 40
INTENSIFIERS = {"очень", "супер", "слишком", "ультра", "мега", "сильно"}
FILLERS = {"как", "будто", "словно"}
PREFIXES = ["пере", "при", "под", "рас", "раз", "обо", "об", "за", "по", "на", "о"]

E_HARD = ["ый", "ая", "ое", "ые", "ого", "ой", "ую", "ым", "ом", "ых", "ыми"]
E_SOFT = ["ий", "ая", "ое", "ие", "ого", "ой", "ую", "им", "ом", "их", "ими", "ем", "ее", "его", "ей", "яя", "юю"]
E_ALL = E_HARD + [e for e in E_SOFT if e not in E_HARD]
# (суффиксы, окончания, множитель силы) — порядок важен: первое совпадение
SUFFIX_RULES = [
    (["еньк", "оньк"], E_SOFT, 0.8),
    (["ющ", "ущ", "ящ", "ащ"], E_SOFT, 1.2),
    (["ейш", "айш"], E_SOFT, 1.2),
    (["оват", "еват"], E_HARD, 0.6),
    (["вш", "ш"], E_SOFT, 1.0),          # причастия: заледеневший
    (["енн", "нн", "т"], E_HARD, 1.0),   # причастия: замороженный
    (["ист", "ит"], E_HARD, 0.9),        # резинистый
    ([""], E_ALL, 1.0),                  # просто другое окончание
]
ENDINGS = ["ый", "ий", "ой", "овый", "евый", "ный", "яной", "а", "я", "ь", ""]
ALPHABET = set("абвгдежзийклмнопрстуфхцчшщъыьэюя- ")


# ---------------------------------------------------------------- шкала

def _lin(x, lo, hi):
    return (x - lo) / (hi - lo)


def encode(v):
    m, f, t, b, g, s = v
    return [
        _lin(math.log(m), math.log(0.05), math.log(10)),
        _lin(f, 0, 1),
        _lin(t, -100, 20) / 3 if t <= 20 else (3 + _lin(t, 20, 1000) * 6) / 9,
        _lin(b, 0, 1),
        _lin(g, -1, 1),
        _lin(math.log(s), math.log(0.25), math.log(4)),
    ]


def decode(x):
    m, f, t, b, g, s = (min(1.0, max(0.0, v)) for v in x)
    return [
        math.exp(math.log(0.05) + m * (math.log(10) - math.log(0.05))),
        f,
        -100 + t * 3 * 120 if t <= 1 / 3 else 20 + (t * 9 - 3) / 6 * 980,
        b,
        -1 + g * 2,
        math.exp(math.log(0.25) + s * (math.log(4) - math.log(0.25))),
    ]


def scale(values, k):
    """Умножить отклонение от нейтрали на k (в шкале 0..1)."""
    n, x = encode(NEUTRAL), encode(values)
    return decode([a + (b - a) * k for a, b in zip(n, x)])


# ---------------------------------------------------------------- утилиты

def normalize(text):
    t = text.lower().replace("ё", "е")
    return " ".join("".join(c for c in t if c in ALPHABET).split())


def levenshtein(a, b, limit):
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class CharModel:
    def __init__(self, path):
        m = json.loads(path.read_text(encoding="utf-8"))
        self.m = m
        self.ngr = m["ngrams"]
        self.roots = set(m["roots"])
        self.suf = set(m["phys_suffixes"])

    def grams(self, w, lo, hi):
        return [w[i:i + n] for n in range(lo, hi + 1) for i in range(len(w) - n + 1)]

    def mean(self, ids):
        dim = len(self.m["emb"][0])
        v = [0.0] * dim
        for i in ids:
            for k, x in enumerate(self.m["emb"][i]):
                v[k] += x
        return [x / len(ids) for x in v] if ids else v

    @staticmethod
    def dense(w, b, x, relu=True):
        out = [sum(a * c for a, c in zip(row, x)) + bb for row, bb in zip(w, b)]
        return [max(0.0, o) for o in out] if relu else out

    def __call__(self, word):
        w = f"<{word}>"
        lo, hi = self.m["root_n"]
        if not any(g in self.roots for g in self.grams(w, lo, hi)):
            return None
        gs = [g for g in self.grams(w, self.m["n_min"], self.m["n_max"]) if g in self.ngr]
        if not gs:
            return None
        h = self.dense(self.m["l1_w"], self.m["l1_b"], self.mean([self.ngr[g] for g in gs]))
        hr = self.dense(self.m["pl_w"], self.m["pl_b"],
                        self.mean([self.ngr[g] for g in gs if g not in self.suf]))
        z = sum(a * c for a, c in zip(self.m["phys_w"], hr)) + self.m["phys_b"]
        p = 1 / (1 + math.exp(-z))
        if p < 0.5:
            return None
        d = self.dense(self.m["delta_w"], self.m["delta_b"], h, relu=False)
        return decode([n + p * x for n, x in zip(self.m["neutral_enc"], d)])


# ---------------------------------------------------------------- поиск

class Lookup:
    def __init__(self, assets=ASSETS):
        self.words = json.loads((assets / "words.json").read_text(encoding="utf-8"))
        self.not_phys = set((assets / "not_physical.txt").read_text(encoding="utf-8").split())
        self.char = CharModel(assets / "char_model.json")
        self.by_len = {}
        for w in list(self.words) + sorted(self.not_phys):
            self.by_len.setdefault(len(w), []).append(w)

    def _stems(self, w):
        """(основа, множитель) для каждого правила суффикса, без приставки."""
        out = []
        for cores, ends, k in SUFFIX_RULES:
            for c in cores:
                for e in ends:
                    tail = c + e
                    if w.endswith(tail) and len(w) - len(tail) >= 3:
                        out.append((w[:len(w) - len(tail)], k))
        return out

    def _heads(self, w):
        heads = [(w, False)]
        for p in PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 4:
                heads.append((w[len(p):], True))
        return heads

    def light_strip(self, w):
        """-> (найденное слово, множитель, физично ли) или None."""
        for head, cut_prefix in self._heads(w):
            for stem, k in self._stems(head):
                for e in ENDINGS:
                    cand = stem + e
                    if cand == w or len(cand) < 3:
                        continue
                    if cand in self.words:
                        return cand, k, True
                    if cand in self.not_phys:
                        return cand, k, False
        return None

    def deep_strip(self, w):
        for stem, k in self._stems(w):
            for cut in (1, 2, 3):
                s = stem[:len(stem) - cut]
                if len(s) < 5:
                    break
                for e in ENDINGS:
                    if s + e in self.words:
                        return s + e, k
        return None

    def fuzzy(self, w):
        n = len(w)
        if n < 5:
            return None
        lim = 1 if n < 10 else 2
        best = None
        for L in range(n - lim, n + lim + 1):
            for cand in self.by_len.get(L, []):
                d = levenshtein(w, cand, lim)
                if d <= lim and (best is None or d < best[0]):
                    best = (d, cand)
        return best[1] if best else None

    def __call__(self, text):
        """-> (6 значений или None, источник)."""
        t = normalize(text)
        if not t:
            return None, "пусто"
        word, boost = None, 1.0
        for tok in t.split():
            if tok == "не":
                return None, "не-X"
            if tok in INTENSIFIERS:
                boost *= 1.5
            elif tok not in FILLERS:
                word = tok
        if word is None:
            return None, "пусто"
        if len(word) > MAX_LEN:
            return None, "длинное"

        def hit(vals, src):
            return (scale(vals, boost) if boost != 1.0 else list(vals)), src

        if word in self.words:
            return hit(self.words[word], "словарь")
        if word in self.not_phys:
            return None, "нефизическое"
        ls = self.light_strip(word)
        if ls:
            base, k, phys = ls
            if not phys:
                return None, "нефизическое"
            return hit(scale(self.words[base], k), "срезка")
        fz = self.fuzzy(word)
        if fz:
            if fz in self.not_phys:
                return None, "нефизическое"
            return hit(self.words[fz], "опечатка")
        cv = self.char(word)
        if cv is not None:
            return hit(cv, "нейросеть")
        ds = self.deep_strip(word)
        if ds:
            base, k = ds
            return hit(scale(self.words[base], k), "глубокая срезка")
        return None, "не знаю"


def fmt(v):
    if v is None:
        return "—"
    names = ["масса", "трение", "темп", "упруг", "грав", "размер"]
    diff = [f"{n} {x:.3g}" for n, x, z in zip(names, v, NEUTRAL)
            if not math.isclose(x, z, rel_tol=0.05, abs_tol=0.02)]
    return ", ".join(diff) or "без изменений"


if __name__ == "__main__":
    lk = Lookup()
    for arg in sys.argv[1:]:
        v, src = lk(arg)
        print(f"{arg:22} [{src}] {fmt(v)}")
