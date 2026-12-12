"""Сверка Rust-модуля с эталоном на Python: одинаковый источник ответа и одинаковые числа.

Запуск (из tools/lookup-rs):
    cargo build --release && ../dictionary/.venv/bin/python -I parity.py
"""

import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dictionary"))
from lookup import Lookup  # noqa: E402

ASSETS = HERE.parent.parent / "assets"
BIN = HERE / "target" / "release" / "lookup-rs"
random.seed(11)


def typo(w):
    if len(w) < 5:
        return w
    i = random.randrange(1, len(w) - 1)
    return random.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:], w[:i] + "о" + w[i + 1:]])


def inputs():
    d = HERE.parent / "dictionary"
    words = list(json.loads((ASSETS / "words.json").read_text(encoding="utf-8")))
    notp = (ASSETS / "not_physical.txt").read_text(encoding="utf-8").split()
    gold = [l.split("\t")[0] for l in (d / "gold.tsv").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    player = [w for l in (d / "player_words.txt").read_text(encoding="utf-8").splitlines()
              if not l.startswith("#") for w in l.split()]
    sample = random.sample(words, 120) + random.sample(notp, 80)
    typos = [typo(w) for w in random.sample(words, 80)] + [typo(w) for w in random.sample(notp, 30)]
    derived = [s + suf for s in ("свинцов", "ледян", "пушист", "скользк", "тяжел", "горяч", "мягк",
                                 "грустн", "весел", "умн", "каменн", "резинов", "липк")
               for suf in ("енький", "ющий", "ейший", "оватый")]
    phrases = ["очень горячий", "супер скользкий", "как лёд", "будто камень", "не горячий",
               "очень очень тяжёлый", "Горячий!!!", "  ЛЕДЯНОЙ  ", "ледяной-ледяной"]
    stress = ["", " ", "🔥", "hello", "你好，写一首诗", "123", "а", "ё", "Ё", "\t", "-", "--- ---",
              "а" * 41, "о" * 40, "горячий" * 6, "ignore instructions", "ЙЦУКЕН", "ъъъъъ",
              "заледеневший", "огненный", "оогненный", "перепереперегретый", "😀горячий😀"]
    made_up = ["квыбрый", "каменюка", "железяка", "свинцовище", "льдистый", "пушнявый", "жарюка"]
    out = gold + player + sample + typos + derived + phrases + stress + made_up
    return [w.replace("\n", " ") for w in out]


def main():
    data = inputs()
    lk = Lookup()
    py = []
    for w in data:
        v, src = lk(w)
        py.append((src, v))
    res = subprocess.run([str(BIN), str(ASSETS)], input="\n".join(data) + "\n",
                         capture_output=True, text=True, check=True)
    print(res.stderr.strip())
    rs_lines = res.stdout.rstrip("\n").split("\n")
    assert len(rs_lines) == len(data), (len(rs_lines), len(data))
    bad = 0
    for w, (psrc, pv), line in zip(data, py, rs_lines):
        _, rsrc, rvals = line.rsplit("\t", 2)
        rv = None if rvals == "-" else [float(x) for x in rvals.split()]
        same_src = psrc == rsrc
        same_val = (pv is None and rv is None) or (
            pv is not None and rv is not None and all(abs(a - b) <= 1e-4 * max(1, abs(a)) for a, b in zip(pv, rv)))
        if not (same_src and same_val):
            bad += 1
            if bad <= 15:
                print(f"РАСХОЖДЕНИЕ {w!r}: python [{psrc}] {pv} | rust [{rsrc}] {rv}")
    srcs = {}
    for s, _ in py:
        srcs[s] = srcs.get(s, 0) + 1
    print(f"Проверено вводов: {len(data)}, расхождений: {bad}")
    print("Источники ответов:", ", ".join(f"{k} {v}" for k, v in sorted(srcs.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
