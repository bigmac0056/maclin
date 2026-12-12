"""Собирает обучающие данные для маленькой модели «слово → 6 цифр».

Модель нужна только для слов, которых НЕТ в words.json, поэтому её учим
обобщать: проверочные слова (valid) не встречаются в обучающих (train).

Выход модели — 6 уровней 0–9 через пробел: «масса трение температура упругость гравитация размер»,
или «?» для нефизического слова. Код игры переводит уровни обратно в числа (см. levels.py / README).

Запуск (из tools/ai):  ../dictionary/.venv/bin/python -I make_dataset.py
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dictionary"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pymorphy3  # noqa: E402

import bake  # noqa: E402
from levels import SYSTEM, to_levels  # noqa: E402

NEUTRAL_LEVELS = to_levels([bake.NEUTRAL[k] for k in bake.KEYS])

random.seed(42)
OUT = HERE / "data"

INTENSIFIERS = ["очень", "супер", "слишком", "ультра"]


def typo(w: str) -> str:
    """Одна случайная опечатка: пропуск, замена соседней буквой или перестановка."""
    if len(w) < 6:
        return w
    i = random.randrange(1, len(w) - 1)
    kind = random.choice(["drop", "swap", "dup"])
    if kind == "drop":
        return w[:i] + w[i + 1:]
    if kind == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return w[:i] + w[i] + w[i:]


def amplified(vals):
    n = np.array([bake.NEUTRAL[k] for k in bake.KEYS])
    return n + (np.array(vals) - n) * 1.5


def example(word: str, answer: str):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": word},
        {"role": "assistant", "content": answer},
    ]}


def main():
    values, nulls, nouns = bake.load_seed()
    space = bake.Space()
    pred = bake.Predictor(space, values, nulls)
    morph = pymorphy3.MorphAnalyzer()

    # Физические леммы: опорные + надёжно предсказанные
    physical = {w: bake.clamp(v) for w, v in values.items()}
    unknown = set(nulls)
    for lemma in bake.candidate_lemmas(space, morph):
        if lemma in physical or lemma in unknown:
            continue
        vec = space.vec(lemma)
        if vec is None:
            continue
        vals, conf, top = pred.predict(vec)
        if vals is not None and conf >= 0.58 and not bake.RELATIONAL.search(lemma) and "-" not in lemma:
            physical[lemma] = bake.clamp(vals)
        elif vals is None and conf > 0.45 and pred.null[top[0]]:
            # Уверенно нефизическое: ближайший сосед — из «нефизических»
            unknown.add(lemma)

    phys = sorted(physical)
    unk = sorted(unknown)
    random.shuffle(phys)
    random.shuffle(unk)
    # Нефизических — примерно треть от физических, иначе модель привыкает отвечать «ничего»
    unk = unk[: len(phys) // 3 + len(nulls)]
    # 10% слов — только в проверке
    pv, uv = len(phys) // 10, len(unk) // 10
    splits = {"valid": (phys[:pv], unk[:uv]), "train": (phys[pv:], unk[uv:])}

    OUT.mkdir(exist_ok=True)
    for name, (pw, uw) in splits.items():
        rows = []
        for w in pw:
            v = physical[w]
            lv = to_levels(v)
            forms = sorted(bake.forms(morph, w, noun=w in nouns))
            rows.append(example(w, lv))
            if name == "train" and w in values:
                rows.append(example(w, lv))  # размеченные вручную — дважды
            for f in random.sample(forms, min(2, len(forms))):
                if f != w:
                    rows.append(example(f, lv))
            if name == "train":
                if random.random() < 0.3:
                    rows.append(example(typo(random.choice(forms)), lv))
                if random.random() < 0.2:
                    rows.append(example(f"{random.choice(INTENSIFIERS)} {w}",
                                        to_levels(bake.clamp(amplified(v)))))
        for w in uw:
            # Нефизическое слово = «ничего не меняется» (нейтральные уровни)
            rows.append(example(w, NEUTRAL_LEVELS))
        random.shuffle(rows)
        path = OUT / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} примеров ({len(pw)} физических слов, {len(uw)} нефизических) -> {path}")


if __name__ == "__main__":
    main()
