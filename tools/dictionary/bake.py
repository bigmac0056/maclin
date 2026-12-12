"""Запекает словарь «слово → физические свойства» для игры.

1. Берёт опорные слова из seed.txt (разметка вручную/ИИ).
2. Через navec (векторы смыслов русских слов) находит для каждого
   прилагательного русского языка ближайшие опорные слова и усредняет их значения.
3. Через pymorphy3 добавляет все формы слова (горячая, горячего, горячим...).
4. Пишет ../../assets/words.json: {"словоформа": [масса, трение, темп, упругость, гравитация, размер]}.

Запуск (из tools/dictionary):
    .venv/bin/python -I bake.py            # собрать словарь
    .venv/bin/python -I bake.py --eval     # проверить качество на опорных словах
    .venv/bin/python -I bake.py --show свинцовый чугунный пушистый
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pymorphy3
from navec import Navec

HERE = Path(__file__).resolve().parent
SEED = HERE / "seed.txt"
MODEL = HERE / "model" / "navec_hudlit_v1_12B_500K_300d_100q.tar"
OUT = HERE.parent.parent / "assets" / "words.json"

KEYS = ["m", "f", "t", "b", "g", "s"]
NEUTRAL = {"m": 1.0, "f": 0.5, "t": 20.0, "b": 0.1, "g": 1.0, "s": 1.0}
LIMITS = {"m": (0.05, 10), "f": (0, 1), "t": (-100, 1000), "b": (0, 1), "g": (-1, 1), "s": (0.25, 4)}
# Масштаб каждого параметра — чтобы ошибки разных параметров были сравнимы.
SPAN = np.array([LIMITS[k][1] - LIMITS[k][0] for k in KEYS])

TOP_K = 7          # сколько опорных соседей усреднять
SHARPNESS = 12.0   # чем больше, тем сильнее ближайший сосед перевешивает остальных
MIN_SIM = 0.52     # ниже этого сходства слово считаем незнакомым
MARGIN = 0.03      # физический сосед должен быть ближе нефизического хотя бы на столько
NULL_SHARE = 0.45  # если «нефизические» соседи весят больше этой доли — незнакомое

ADJ_TAGS = {"ADJF", "ADJS", "PRTF", "PRTS", "COMP"}
CYR = re.compile(r"^[а-яё-]{3,24}$")
# Относительные прилагательные (лидийский, елизаветинский, геодезический) почти
# никогда не про физику. Если такое слово физическое — его надо вписать в seed.txt.
RELATIONAL = re.compile(r"(ский|цкий|ческий|ический|ованный|ионный|альный|арный)$")


def norm(w: str) -> str:
    return w.strip().lower().replace("ё", "е")


# ---------------------------------------------------------------- seed

def load_seed():
    """Возвращает (свойства, нулевые, существительные): лемма -> вектор из 6 чисел."""
    labels: dict[str, list[np.ndarray]] = {}
    nulls: set[str] = set()
    nouns: set[str] = set()
    params, is_null, is_noun = None, False, False
    for raw in SEED.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            body = line.strip("[]").split()
            is_null = body == ["null"]
            is_noun = "n" in body
            params = dict(NEUTRAL)
            for tok in body:
                if "=" in tok:
                    k, v = tok.split("=")
                    params[k] = float(v)
            continue
        for word in line.split(","):
            word = norm(word)
            if not word or " " in word:
                continue
            if is_null:
                nulls.add(word)
            else:
                labels.setdefault(word, []).append(np.array([params[k] for k in KEYS]))
                if is_noun:
                    nouns.add(word)
    # Слово в нескольких группах (жирный = тяжёлый + скользкий) — среднее
    values = {w: np.mean(v, axis=0) for w, v in labels.items()}
    nulls -= set(values)
    return values, nulls, nouns


# ---------------------------------------------------------------- vectors

class Space:
    def __init__(self):
        self.navec = Navec.load(str(MODEL))

    def vec(self, word: str):
        for w in (word, word.replace("е", "ё")):
            if w in self.navec:
                v = self.navec[w].astype(np.float32)
                return v / (np.linalg.norm(v) + 1e-9)
        return None


class Predictor:
    def __init__(self, space: Space, values: dict, nulls: set):
        self.words, vecs, vals, null_flags = [], [], [], []
        for w, v in values.items():
            e = space.vec(w)
            if e is not None:
                self.words.append(w); vecs.append(e); vals.append(v); null_flags.append(False)
        for w in nulls:
            e = space.vec(w)
            if e is not None:
                self.words.append(w); vecs.append(e); vals.append(np.zeros(6)); null_flags.append(True)
        self.E = np.stack(vecs)
        self.V = np.stack(vals)
        self.null = np.array(null_flags)
        self.space = space

    def predict(self, vec, exclude: int | None = None):
        """-> (значения или None, уверенность, соседи)."""
        sims = self.E @ vec
        if exclude is not None:
            sims[exclude] = -1
        top = np.argsort(-sims)[:TOP_K]
        if sims[top[0]] < MIN_SIM:
            return None, float(sims[top[0]]), top
        real_best = sims[~self.null].max() if (~self.null).any() else -1
        null_best = sims[self.null].max() if self.null.any() else -1
        if real_best < MIN_SIM or real_best - null_best < MARGIN:
            return None, float(sims[top[0]]), top
        w = np.exp((sims[top] - sims[top[0]]) * SHARPNESS)
        w /= w.sum()
        null_w = w[self.null[top]].sum()
        if null_w > NULL_SHARE:
            return None, float(sims[top[0]]), top
        real = ~self.null[top]
        w_real = w[real] / w[real].sum()
        return w_real @ self.V[top][real], float(sims[top[0]]), top


def clamp(v):
    return [round(float(np.clip(x, *LIMITS[k])), 2) for x, k in zip(v, KEYS)]


# ---------------------------------------------------------------- bake

def candidate_lemmas(space: Space, morph):
    """Все прилагательные и причастия из словаря navec, приведённые к лемме."""
    lemmas = set()
    for w in space.navec.vocab.words:
        if not CYR.match(w):
            continue
        p = morph.parse(w)[0]
        if p.tag.POS in ADJ_TAGS and p.score > 0.3:
            lemmas.add(norm(p.normal_form))
    return lemmas


VERB_FORMS = {"INFN", "PRTF", "PRTS"}


def forms(morph, lemma: str, noun: bool):
    """Все формы леммы. Для глагола-леммы (так pymorphy нормализует причастия:
    «замороженный» → «заморозить») берём инфинитив и все причастия."""
    out = {lemma}
    for p in morph.parse(lemma):
        if norm(p.normal_form) != lemma:
            continue
        if noun and p.tag.POS == "NOUN":
            out.update(norm(f.word) for f in p.lexeme)
            break
        if not noun and p.tag.POS in ADJ_TAGS:
            out.update(norm(f.word) for f in p.lexeme)
            break
        if not noun and p.tag.POS == "INFN":
            out.update(norm(f.word) for f in p.lexeme if f.tag.POS in VERB_FORMS)
            break
    else:
        # Лемма — само причастие («замороженный»): берём его формы с тем же залогом и временем
        for p in morph.parse(lemma):
            if not noun and p.tag.POS in {"PRTF", "PRTS"} and norm(p.word) == lemma:
                out.update(norm(f.word) for f in p.lexeme
                           if f.tag.POS in {"PRTF", "PRTS"}
                           and f.tag.tense == p.tag.tense and f.tag.voice == p.tag.voice)
                break
    return {f for f in out if CYR.match(f)}


LABELS = HERE / "labeling" / "labels.tsv"
NEUTRAL_LEVELS = [5, 4, 3, 1, 9, 4]


def load_labels():
    """Разметка агентов: лемма -> значения (физические) ; нефизические пропускаем."""
    sys.path.insert(0, str(HERE.parent / "ai"))
    from levels import from_levels
    out = {}
    if not LABELS.exists():
        return out
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        w, lab = line.split("\t")
        if lab == "null":
            continue
        lv = [int(x) for x in lab.split()]
        vals = from_levels(lab)
        # Нейтральная цифра = точно нейтральное значение (округление уровней его не возвращает)
        vals = [NEUTRAL[k] if d == n else v for d, n, v, k in zip(lv, NEUTRAL_LEVELS, vals, KEYS)]
        out[w] = np.array(vals)
    return out


def bake():
    values, nulls, nouns = load_seed()
    print(f"Опорных слов: {len(values)} (из них существительных {len(nouns)}), нефизических: {len(nulls)}")
    space = Space()
    pred = Predictor(space, values, nulls)
    morph = pymorphy3.MorphAnalyzer()

    print("Ищу прилагательные в navec...")
    lemmas = candidate_lemmas(space, morph)
    print(f"Кандидатов-лемм: {len(lemmas)}")

    result: dict[str, tuple[float, list]] = {}  # форма -> (уверенность, значения)

    def put(lemma, vals, conf, noun=False):
        for f in forms(morph, lemma, noun):
            if f not in result or result[f][0] < conf:
                result[f] = (conf, vals)

    labels = load_labels()
    if labels and "--knn" not in sys.argv:
        # Все кандидаты размечены агентами: берём разметку, а не догадки navec
        for w, v in labels.items():
            put(w, clamp(v), 1.5)
        print(f"Из разметки агентов: {len(labels)} физических лемм")
        lemmas = set()

    kept = 0
    for lemma in lemmas:
        if lemma in values or lemma in nulls or "-" in lemma or RELATIONAL.search(lemma):
            continue
        vec = space.vec(lemma)
        if vec is None:
            continue
        vals, conf, _ = pred.predict(vec)
        if vals is None:
            continue
        put(lemma, clamp(vals), conf)
        kept += 1

    # Опорные слова — с максимальной уверенностью, поверх предсказанных
    for w, v in values.items():
        put(w, clamp(v), 2.0, noun=w in nouns)

    words = {f: v for f, (_, v) in sorted(result.items())}

    # Известные НЕфизические леммы: игра сразу отвечает «не знаю», без попыток угадать опечатку
    not_phys = set(nulls)
    if LABELS.exists():
        not_phys |= {l.split("\t")[0] for l in LABELS.read_text(encoding="utf-8").splitlines()
                     if l.endswith("\tnull")}
    auto = HERE / "labeling" / "auto_negatives.txt"
    if auto.exists():
        not_phys |= set(auto.read_text(encoding="utf-8").split())
    not_phys -= set(words)
    (OUT.parent / "not_physical.txt").write_text("\n".join(sorted(not_phys)) + "\n", encoding="utf-8")
    print(f"Нефизических лемм для игры: {len(not_phys)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(words, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Предсказано лемм: {kept}")
    print(f"Словоформ в словаре: {len(words)}")
    print(f"Файл: {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")


# ---------------------------------------------------------------- проверка

def evaluate():
    """Убираем каждое опорное слово по очереди и предсказываем его по остальным."""
    values, nulls, _ = load_seed()
    space = Space()
    pred = Predictor(space, values, nulls)
    errs, unknown, null_ok, null_total = [], 0, 0, 0
    for i, w in enumerate(pred.words):
        vals, _, _ = pred.predict(pred.E[i], exclude=i)
        if pred.null[i]:
            null_total += 1
            null_ok += vals is None
        elif vals is None:
            unknown += 1
        else:
            errs.append(np.abs((vals - pred.V[i]) / SPAN))
    errs = np.array(errs)
    n_real = int((~pred.null).sum())
    print(f"Физических слов: {n_real}; предсказано {len(errs)}, сочтено незнакомыми {unknown}")
    print("Средняя ошибка по параметрам (доля от диапазона):")
    for k, e in zip(KEYS, errs.mean(axis=0)):
        print(f"  {k}: {e:.3f}")
    print(f"Нефизические распознаны как незнакомые: {null_ok}/{null_total}")


def show(words):
    values, nulls, _ = load_seed()
    space = Space()
    pred = Predictor(space, values, nulls)
    for w in words:
        w = norm(w)
        vec = space.vec(w)
        if vec is None:
            print(f"{w}: нет в navec"); continue
        vals, conf, top = pred.predict(vec)
        neigh = ", ".join(f"{pred.words[i]}{'(∅)' if pred.null[i] else ''}" for i in top[:4])
        res = "НЕЗНАКОМОЕ" if vals is None else dict(zip(KEYS, clamp(vals)))
        print(f"{w}: {res}  | сходство {conf:.2f} | соседи: {neigh}")


if __name__ == "__main__":
    if "--eval" in sys.argv:
        evaluate()
    elif "--show" in sys.argv:
        show(sys.argv[sys.argv.index("--show") + 1:])
    else:
        bake()
