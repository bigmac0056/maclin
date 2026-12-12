"""Своя маленькая нейросеть «слово по буквам → физика» (в стиле fastText).

Слово режется на куски букв (n-граммы 2–5 с границами: «<св», «свин», «нцов», «ый>»),
у каждого куска есть обученный вектор; среднее векторов → маленький перцептрон → 6 уровней 0–9.
Так модель понимает слова, которых нет в словаре: «свинцовенький», «ледянющий», опечатки.

Обучение — на данных из data/*.jsonl (те же, что для Qwen), на Mac через MLX.
Экспорт — char_model.json: словарь n-грамм и веса; в Rust это ~40 строк кода.

Запуск:  .venv/bin/python -I char_model.py
"""

import json
import random
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent.parent / "assets" / "char_model.json"
NEUTRAL = [5, 4, 3, 1, 9, 4]
NAMES = ["масса", "трение", "темп.", "упруг.", "грав.", "размер"]

N_MIN, N_MAX = 2, 5
MAX_NGRAMS = 30000
DIM, HIDDEN = 32, 64
EPOCHS, BATCH, LR = 25, 128, 3e-3
DROPOUT, WD = 0.3, 1e-2

random.seed(0)
mx.random.seed(0)


def ngrams(word: str):
    w = f"<{word.lower().replace('ё', 'е')}>"
    return [w[i:i + n] for n in range(N_MIN, N_MAX + 1) for i in range(len(w) - n + 1)]


def load(name):
    rows = []
    for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)["messages"]
        word, ans = m[1]["content"], m[2]["content"]
        if " " in word:  # «очень X» обрабатывает код игры, модели это не нужно
            continue
        rows.append((word, [int(x) for x in ans.split()]))
    return rows


class CharNet(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, DIM)
        self.l1 = nn.Linear(DIM, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 6)
        self.drop = nn.Dropout(DROPOUT)

    def __call__(self, ids, mask):
        e = self.emb(ids) * mask[..., None]
        v = e.sum(axis=1) / mx.maximum(mask.sum(axis=1, keepdims=True), 1)
        return self.l2(self.drop(nn.relu(self.l1(self.drop(v)))))


def encode(rows, vocab, max_len):
    ids = np.zeros((len(rows), max_len), dtype=np.int32)
    mask = np.zeros((len(rows), max_len), dtype=np.float32)
    y = np.zeros((len(rows), 6), dtype=np.float32)
    for i, (w, lv) in enumerate(rows):
        g = [vocab[x] for x in ngrams(w) if x in vocab][:max_len]
        ids[i, :len(g)] = g
        mask[i, :len(g)] = 1
        y[i] = np.array(lv) / 9
    return mx.array(ids), mx.array(mask), mx.array(y)


def report(model, rows, ids, mask, title):
    pred = np.clip(np.round(np.array(model(ids, mask)) * 9), 0, 9).astype(int)
    want = np.array([lv for _, lv in rows])
    neutral = np.array(NEUTRAL)
    is_n_w = (want == neutral).all(1)
    # «незнакомое», если все уровни в пределах ±1 от нейтральных
    is_n_p = (np.abs(pred - neutral) <= 1).all(1)
    phys = ~is_n_w
    err = np.abs(pred[phys] - want[phys]).mean(0)
    print(f"{title}: физика/не физика угадана {np.mean(is_n_w == is_n_p):.1%}; "
          f"ошибка в уровнях: " + ", ".join(f"{n} {e:.2f}" for n, e in zip(NAMES, err)))
    return pred


def main():
    train, valid = load("train"), load("valid")
    counts = Counter(g for w, _ in train for g in ngrams(w))
    vocab = {g: i + 1 for i, (g, c) in enumerate(counts.most_common(MAX_NGRAMS)) if c >= 3}
    max_len = max(len(ngrams(w)) for w, _ in train + valid)
    print(f"Обучающих слов: {len(train)}, проверочных: {len(valid)}, n-грамм: {len(vocab)}")

    tr, va = encode(train, vocab, max_len), encode(valid, vocab, max_len)
    model = CharNet(len(vocab) + 1)
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)

    def loss_fn(m, ids, mask, y):
        return nn.losses.mse_loss(m(ids, mask), y)

    step = nn.value_and_grad(model, loss_fn)
    n = len(train)
    for ep in range(EPOCHS):
        perm = np.random.permutation(n)
        for s in range(0, n, BATCH):
            b = mx.array(perm[s:s + BATCH])
            loss, grads = step(model, tr[0][b], tr[1][b], tr[2][b])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        if (ep + 1) % 5 == 0:
            model.eval(); vl = loss_fn(model, *va).item(); model.train()
            print(f"эпоха {ep + 1}: train {loss.item():.4f}  valid {vl:.4f}")

    model.eval()
    report(model, train, tr[0], tr[1], "Обучающие")
    pred = report(model, valid, va[0], va[1], "Проверочные (новые слова)")
    for (w, lv), p in list(zip(valid, pred))[:15]:
        print(f"  {w:20} нужно {' '.join(map(str, lv))}   модель {' '.join(map(str, p))}")

    for w in ["свинцовенький", "ледянющий", "раскалённенький", "пушистенький",
              "тяжеленный", "скользенький", "резинистый", "грустный", "юридический"]:
        i, m_, _ = encode([(w, NEUTRAL)], vocab, max_len)
        p = np.clip(np.round(np.array(model(i, m_))[0] * 9), 0, 9).astype(int)
        print(f"  {w:20} → {' '.join(map(str, p))}")

    params = dict(nn.utils.tree_flatten(model.parameters()))
    export = {
        "n_min": N_MIN, "n_max": N_MAX, "neutral": NEUTRAL,
        "ngrams": {g: i for g, i in vocab.items()},
        "emb": np.round(np.array(params["emb.weight"]), 3).tolist(),
        "l1_w": np.round(np.array(params["l1.weight"]), 4).tolist(),
        "l1_b": np.round(np.array(params["l1.bias"]), 4).tolist(),
        "l2_w": np.round(np.array(params["l2.weight"]), 4).tolist(),
        "l2_b": np.round(np.array(params["l2.bias"]), 4).tolist(),
    }
    OUT.write_text(json.dumps(export, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Экспорт: {OUT} ({OUT.stat().st_size / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
