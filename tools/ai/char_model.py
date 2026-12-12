"""Своя маленькая нейросеть «слово по буквам → физика» (в стиле fastText), версия 2.

Что изменилось по советам эксперта:
- учим на разметке агентов (≈1100 физических лемм) и ≈14 тыс. настоящих нефизических слов;
- цель непрерывная (шкала 0..1 из levels.encode), без округления до уровней;
- две головы: «насколько физично» (вероятность) и «отклонение от нейтрали»;
  итог = нейтраль + p(физично) × отклонение — неуверенная модель плавно уходит в «ничего»;
- фильтр «знакомый корень»: если ни один кусок слова длиной 4–5 букв (кроме частых суффиксов)
  не встречался в физических словах обучения — ответ «не знаю», без случайной физики;
- масса и гравитация весят в ошибке вдвое больше (сильнее всего меняют игру).

Запуск (из tools/ai):  .venv/bin/python -I char_model.py
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = Path(__file__).resolve().parent
DICT = HERE.parent / "dictionary"
OUT = HERE.parent.parent / "assets" / "char_model.json"
sys.path.insert(0, str(HERE))
from levels import encode  # noqa: E402

NEUTRAL_VALUES = [1.0, 0.5, 20.0, 0.1, 1.0, 1.0]
NEUTRAL_ENC = encode(NEUTRAL_VALUES)
NAMES = ["масса", "трение", "темп.", "упруг.", "грав.", "размер"]
PARAM_W = np.array([2, 1, 1, 1, 2, 1], dtype=np.float32)

N_MIN, N_MAX = 2, 5
ROOT_N = (4, 5)
SUFFIX_SHARE = 0.02     # n-грамма в >2 % лемм — это суффикс, а не корень
DIM, HIDDEN = 32, 64
EPOCHS, BATCH, LR, WD, DROPOUT = 10, 256, 3e-3, 1e-2, 0.15
FORMS_PER_LEMMA = 3
MAX_NGRAMS = 20000

random.seed(0)
np.random.seed(0)
mx.random.seed(0)


def norm(w):
    return w.strip().lower().replace("ё", "е")


def ngrams(word, lo=N_MIN, hi=N_MAX):
    w = f"<{norm(word)}>"
    return [w[i:i + n] for n in range(lo, hi + 1) for i in range(len(w) - n + 1)]


# ---------------------------------------------------------------- данные

def load_data():
    """-> {лемма: значения или None}, функция форм."""
    sys.path.insert(0, str(DICT))
    import bake
    import pymorphy3
    values, nulls, nouns = bake.load_seed()
    labels = bake.load_labels()
    lemmas = {w: None for w in nulls}
    for line in (DICT / "labeling" / "labels.tsv").read_text(encoding="utf-8").splitlines():
        w, lab = line.split("\t")
        if lab == "null":
            lemmas[w] = None
    for w in (DICT / "labeling" / "auto_negatives.txt").read_text(encoding="utf-8").split():
        lemmas.setdefault(w, None)
    lo, hi = [0.05, 0, -100, 0, -1, 0.25], [10, 1, 1000, 1, 1, 4]
    for w, v in {**labels, **values}.items():
        lemmas[w] = [float(x) for x in np.clip(v, lo, hi)]

    # Аугментация: производные от физических прилагательных (свинцовый → свинцовенький,
    # свинцовющий, свинцовейший). Иначе модель доверяет суффиксу «-енький», который
    # в нефизических словах встречается сотнями, больше, чем корню.
    from levels import decode
    neutral = np.array(NEUTRAL_ENC)
    augmented = {}
    for w, v in list(lemmas.items()):
        if v is None or w in nouns or w[-2:] not in ("ый", "ий", "ой"):
            continue
        stem = w[:-2]
        delta = np.array(encode(v)) - neutral
        for suffix, k in (("енький", 0.8), ("ющий", 1.2), ("ущий", 1.2), ("ейший", 1.2)):
            aug = stem + suffix
            if aug not in lemmas:
                augmented[aug] = decode(np.clip(neutral + delta * k, 0, 1))
    lemmas.update(augmented)
    print(f"Аугментация: +{len(augmented)} производных слов")
    morph = pymorphy3.MorphAnalyzer()

    def forms(w):
        fs = sorted(bake.forms(morph, w, noun=w in nouns) - {w})
        return [w] + random.sample(fs, min(FORMS_PER_LEMMA - 1, len(fs)))

    return lemmas, forms


PREFIXES = ("пере", "при", "под", "рас", "раз", "обо", "об", "за", "по", "на", "о")


def family(w):
    """Семья корня: срезать приставку и взять первые 5 букв (ледяной ~ обледенелый ~ ледянющий)."""
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 5:
            w = w[len(p):]
            break
    return w[:5]


def expand(lemmas, forms, keys):
    return [(f, lemmas[w]) for w in keys for f in forms(w)]


# ---------------------------------------------------------------- модель

class CharNet(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, DIM)
        self.l1 = nn.Linear(DIM, HIDDEN)
        self.delta = nn.Linear(HIDDEN, 6)
        # Голова «физично ли» видит только КОРНЕВЫЕ куски (без частых суффиксов),
        # чтобы «-енький» не мог перевесить корень «свинц».
        self.pl = nn.Linear(DIM, 32)
        self.phys = nn.Linear(32, 1)
        self.drop = nn.Dropout(DROPOUT)

    def __call__(self, ids, mask, rmask):
        e = self.emb(ids)
        v = (e * mask[..., None]).sum(axis=1) / mx.maximum(mask.sum(axis=1, keepdims=True), 1)
        vr = (e * rmask[..., None]).sum(axis=1) / mx.maximum(rmask.sum(axis=1, keepdims=True), 1)
        h = self.drop(nn.relu(self.l1(self.drop(v))))
        hr = self.drop(nn.relu(self.pl(self.drop(vr))))
        return self.delta(h), self.phys(hr).squeeze(-1)


def encode_rows(rows, vocab, max_len, suffixes):
    ids = np.zeros((len(rows), max_len), dtype=np.int32)
    mask = np.zeros((len(rows), max_len), dtype=np.float32)
    rmask = np.zeros((len(rows), max_len), dtype=np.float32)
    y = np.tile(np.array(NEUTRAL_ENC, dtype=np.float32), (len(rows), 1))
    p = np.zeros(len(rows), dtype=np.float32)
    for i, (w, v) in enumerate(rows):
        gs = [x for x in ngrams(w) if x in vocab][:max_len]
        ids[i, :len(gs)] = [vocab[x] for x in gs]
        mask[i, :len(gs)] = 1
        rmask[i, :len(gs)] = [x not in suffixes for x in gs]
        if v is not None:
            y[i] = encode(v)
            p[i] = 1
    return mx.array(ids), mx.array(mask), mx.array(rmask), mx.array(y), mx.array(p)


def predict(model, ids, mask, rmask, roots_ok):
    model.eval()
    delta, logit = model(ids, mask, rmask)
    prob = np.array(mx.sigmoid(logit))
    out = np.array(NEUTRAL_ENC) + prob[:, None] * np.array(delta)
    return out, (prob >= 0.5) & roots_ok, prob


def to_lv(x):
    return np.clip(np.round(np.asarray(x) * 9), 0, 9).astype(int)


def report(title, rows, out, phys):
    want = np.array([v is not None for _, v in rows])
    tp = (want & phys).sum()
    sel = want & phys
    if sel.any():
        target = np.array([encode(v) for (_, v), s in zip(rows, sel) if s])
        err = np.abs(to_lv(out[sel]) - to_lv(target)).mean(0)
    else:
        err = np.zeros(6)
    print(f"{title}: физика/не физика {(want == phys).mean():.1%} "
          f"(точность {tp / max(phys.sum(), 1):.0%}, полнота {tp / max(want.sum(), 1):.0%}); "
          "ошибка в уровнях: " + ", ".join(f"{n} {e:.2f}" for n, e in zip(NAMES, err)))


def main():
    lemmas, forms = load_data()
    keys = sorted(lemmas)
    random.shuffle(keys)
    # --final: обучить на всех словах (для экспорта).
    # Иначе 10 % отложено для проверки: по умолчанию целыми СЕМЬЯМИ корня (честная цифра для новых
    # корней), с --split=lemma — по леммам (≈ новые формы известных корней).
    final = "--final" in sys.argv
    if final:
        train_keys, valid_keys = keys, []
    elif "--split=lemma" in sys.argv:
        nv = len(keys) // 10
        train_keys, valid_keys = keys[nv:], keys[:nv]
    else:
        fams = sorted({family(w) for w in keys})
        random.shuffle(fams)
        held = set(fams[: len(fams) // 10])
        train_keys = [w for w in keys if family(w) not in held]
        valid_keys = [w for w in keys if family(w) in held]
    train_rows = expand(lemmas, forms, train_keys)
    valid_rows = expand(lemmas, forms, valid_keys) if valid_keys else train_rows[:500]
    n_pos = sum(v is not None for _, v in train_rows)
    print(f"Лемм: {len(keys)} (физических {sum(v is not None for v in lemmas.values())}); "
          f"обучающих форм {len(train_rows)} (физических {n_pos}), проверочных {len(valid_rows)}")

    counts = Counter(g for w, _ in train_rows for g in set(ngrams(w)))
    vocab = {g: i + 1 for i, (g, c) in enumerate(counts.most_common(MAX_NGRAMS)) if c >= 3}
    max_len = max(len(ngrams(w)) for w, _ in train_rows + valid_rows)

    # Корни: куски 4–5 букв из физических слов, кроме частых (суффиксы вроде «нный>»)
    lemma_ngr = Counter(g for w in train_keys for g in set(ngrams(w)))
    suffixes = {g for g, c in lemma_ngr.items() if c > SUFFIX_SHARE * len(train_keys)}
    suffix = {g for g in suffixes if ROOT_N[0] <= len(g) <= ROOT_N[1]}
    roots = {g for w, v in train_rows if v is not None for g in ngrams(w, *ROOT_N)} - suffix
    print(f"n-грамм: {len(vocab)}, корней: {len(roots)}, суффиксов отброшено: {len(suffix)}")

    def roots_ok(rows):
        return np.array([any(g in roots for g in ngrams(w, *ROOT_N)) for w, _ in rows])

    tr = encode_rows(train_rows, vocab, max_len, suffixes)
    va = encode_rows(valid_rows, vocab, max_len, suffixes)
    print(f"Суффиксных кусков (не видны голове «физично ли»): {len(suffixes)}")
    pos_w = ((len(train_rows) - n_pos) / max(n_pos, 1)) ** 0.5  # мягкий вес: меньше ложной «физики»
    pw = mx.array(PARAM_W / PARAM_W.mean())
    neutral = mx.array(NEUTRAL_ENC)

    model = CharNet(len(vocab) + 1)
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)

    def loss_fn(m, ids, mask, rmask, y, p):
        delta, logit = m(ids, mask, rmask)
        weight = 1 + p * (pos_w - 1)
        bce = (nn.losses.binary_cross_entropy(logit, p, with_logits=True, reduction="none") * weight).mean()
        mse = (((neutral + delta - y) ** 2) * pw).mean(axis=1)
        mse = (mse * p).sum() / mx.maximum(p.sum(), 1)
        return bce + 40 * mse

    step = nn.value_and_grad(model, loss_fn)
    n = len(train_rows)
    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(n)
        for s in range(0, n, BATCH):
            b = mx.array(perm[s:s + BATCH])
            loss, grads = step(model, *(t[b] for t in tr))
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        if (ep + 1) % 2 == 0:
            model.eval()
            print(f"эпоха {ep + 1}: train {loss.item():.4f}  valid {loss_fn(model, *va).item():.4f}")

    out, phys, _ = predict(model, tr[0], tr[1], tr[2], roots_ok(train_rows))
    report("Обучающие", train_rows, out, phys)
    out, phys, _ = predict(model, va[0], va[1], va[2], roots_ok(valid_rows))
    title = "Проверочные: формы ИЗВЕСТНЫХ корней" if "--split=lemma" in sys.argv else "Проверочные: НОВЫЕ корни"
    if not final:
        report(title, valid_rows, out, phys)
    out2, phys2, _ = predict(model, va[0], va[1], va[2], np.ones(len(valid_rows), bool))
    if not final:
        report("  …без фильтра корней", valid_rows, out2, phys2)

    test = ["свинцовенький", "ледянющий", "раскалённенький", "пушистенький", "тяжеленный",
            "скользенький", "резинистый", "холоднющий", "горячущий", "каменюка",
            "грустный", "юридический", "квыбрый", "солёный", "громкий", "загородный"]
    rows = [(w, None) for w in test]
    t = encode_rows(rows, vocab, max_len, suffixes)
    o, ph, pr = predict(model, t[0], t[1], t[2], roots_ok(rows))
    for w, x, f, p in zip(test, o, ph, pr):
        print(f"  {w:18} p={p:.2f} → {' '.join(map(str, to_lv(x))) if f else 'не знаю'}")

    if not final:
        print("Это проверочный прогон. Для экспорта: --final")
        return
    params = dict(nn.utils.tree_flatten(model.parameters()))

    def r(k):
        return np.round(np.array(params[k]), 3).tolist()

    export = {
        "version": 3,
        "phys_suffixes": sorted(suffixes),
        "n_min": N_MIN, "n_max": N_MAX, "root_n": list(ROOT_N),
        "neutral_enc": [round(x, 4) for x in NEUTRAL_ENC],
        "ngrams": vocab,
        "roots": sorted(roots),
        "emb": r("emb.weight"),
        "l1_w": r("l1.weight"), "l1_b": r("l1.bias"),
        "delta_w": r("delta.weight"), "delta_b": r("delta.bias"),
        "pl_w": r("pl.weight"), "pl_b": r("pl.bias"),
        "phys_w": r("phys.weight")[0], "phys_b": r("phys.bias")[0],
    }
    OUT.write_text(json.dumps(export, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Экспорт: {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
