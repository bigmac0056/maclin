"""Проверка словаря (и нейросети по буквам) на золотом наборе gold.tsv.

Запуск (из tools/dictionary):
    .venv/bin/python -I eval_gold.py [путь_к_words.json]
Считает отдельно: слово найдено в словаре; если нет — ответ нейросети по буквам.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ai"))
from levels import to_levels  # noqa: E402

WORDS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "assets" / "words.json"
CHAR = HERE.parent.parent / "assets" / "char_model.json"
NEUTRAL = [5, 4, 3, 1, 9, 4]
NAMES = ["масса", "трение", "темп.", "упруг.", "грав.", "размер"]


def load_gold():
    out = []
    for line in (HERE / "gold.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        w, lab = line.split("\t")
        out.append((w.lower().replace("ё", "е"), None if lab == "null" else [int(x) for x in lab.split()]))
    return out


class Char:
    def __init__(self, path):
        m = json.loads(path.read_text(encoding="utf-8"))
        self.m = m
        self.emb = np.array(m["emb"], dtype=np.float32)
        self.l1w, self.l1b = np.array(m["l1_w"]), np.array(m["l1_b"])
        if m.get("version", 1) >= 2:
            self.roots = set(m["roots"])
            self.suffixes = set(m.get("phys_suffixes", []))
        else:
            self.l2w, self.l2b = np.array(m["l2_w"]), np.array(m["l2_b"])

    def __call__(self, word):
        w = f"<{word}>"
        ids = [self.m["ngrams"][w[i:i + n]] for n in range(self.m["n_min"], self.m["n_max"] + 1)
               for i in range(len(w) - n + 1) if w[i:i + n] in self.m["ngrams"]]
        if not ids:
            return None
        v = self.emb[ids].mean(0)
        h = np.maximum(self.l1w @ v + self.l1b, 0)
        if self.m.get("version", 1) >= 2:
            lo, hi = self.m["root_n"]
            roots = self.roots
            if not any(w[i:i + n] in roots for n in range(lo, hi + 1) for i in range(len(w) - n + 1)):
                return None
            if self.m["version"] >= 3:
                # голова «физично ли» — только по корневым кускам
                grams = [w[i:i + n] for n in range(self.m["n_min"], self.m["n_max"] + 1)
                         for i in range(len(w) - n + 1)]
                rid = [self.m["ngrams"][g] for g in grams if g in self.m["ngrams"] and g not in self.suffixes]
                vr = self.emb[rid].mean(0) if rid else np.zeros(self.emb.shape[1])
                hr = np.maximum(np.array(self.m["pl_w"]) @ vr + np.array(self.m["pl_b"]), 0)
                z = np.dot(self.m["phys_w"], hr) + self.m["phys_b"]
            else:
                z = np.dot(self.m["phys_w"], h) + self.m["phys_b"]
            p = 1 / (1 + np.exp(-z))
            if p < 0.5:
                return None
            delta = np.array(self.m["delta_w"]) @ h + np.array(self.m["delta_b"])
            out = np.array(self.m["neutral_enc"]) + p * delta
            return list(np.clip(np.round(out * 9), 0, 9).astype(int))
        out = self.l2w @ h + self.l2b
        lv = np.clip(np.round(out * 9), 0, 9).astype(int)
        return None if (np.abs(lv - NEUTRAL) <= 1).all() else list(lv)


def main():
    words = json.loads(WORDS.read_text(encoding="utf-8"))
    char = Char(CHAR) if CHAR.exists() else None
    gold = load_gold()
    stats = {"dict": [0, 0, []], "char": [0, 0, []]}  # всего, верно физ/нефиз, ошибки
    miss = []
    for w, want in gold:
        if w in words:
            src, got = "dict", [int(x) for x in to_levels(words[w]).split()]
            if got == NEUTRAL:
                got = None
        elif char is not None:
            src, got = "char", char(w)
        else:
            src, got = "char", None
        s = stats[src]
        s[0] += 1
        s[1] += (got is None) == (want is None)
        if got is not None and want is not None:
            s[2].append(np.abs(np.array(got) - np.array(want)))
        if (got is None) != (want is None):
            miss.append(f"{w} [{src}]: нужно {'null' if want is None else want}, вышло {'null' if got is None else [int(x) for x in got]}")
    for src, (n, ok, errs) in stats.items():
        if not n:
            continue
        line = f"{'Словарь' if src == 'dict' else 'Нейросеть'}: {n} слов, физика/не физика верно {ok}/{n} = {ok / n:.0%}"
        if errs:
            e = np.mean(errs, axis=0)
            line += "; ошибка в уровнях: " + ", ".join(f"{a} {b:.1f}" for a, b in zip(NAMES, e))
        print(line)
    print("Промахи «физика / не физика»:")
    for m in miss:
        print("  " + m)


if __name__ == "__main__":
    main()
