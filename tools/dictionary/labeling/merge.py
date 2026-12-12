"""Сводит разметку агентов (out/*.tsv) в labels.tsv и проверяет согласие на дублях.

Дубли (duplicates.txt) размечались двумя разными агентами вслепую.
- оба null → null
- один null, другой физика → спорное, выбрасываем (идёт в «не знаю»)
- оба физика: расхождение > 2 уровней хоть в одном параметре → выбрасываем, иначе среднее

Запуск (из tools/dictionary/labeling):  python3 -I merge.py
"""

import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE = re.compile(r"^(\S+)\t(null|[0-9] [0-9] [0-9] [0-9] [0-9] [0-9])$")


def main():
    votes = defaultdict(list)
    bad = 0
    for f in sorted((HERE / "out").glob("batch_*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = LINE.match(line.strip())
            if not m:
                bad += 1
                continue
            w, lab = m.group(1).lower().replace("ё", "е"), m.group(2)
            votes[w].append(None if lab == "null" else [int(x) for x in lab.split()])

    dups = {l.strip() for l in (HERE / "duplicates.txt").read_text(encoding="utf-8").split()}
    agree_kind = agree_vals = both_phys = dropped = 0
    diffs = []
    final = {}
    for w, vs in votes.items():
        if len(vs) == 1:
            final[w] = vs[0]
            continue
        a, b = vs[0], vs[1]
        if (a is None) == (b is None):
            agree_kind += 1
        if a is None and b is None:
            final[w] = None
        elif a is None or b is None:
            dropped += 1
        else:
            both_phys += 1
            d = max(abs(x - y) for x, y in zip(a, b))
            diffs.append(d)
            if d > 2:
                dropped += 1
            else:
                agree_vals += 1
                final[w] = [round((x + y) / 2) for x, y in zip(a, b)]

    # Второй проход (мягкий вопрос «ожидал бы игрок эффект?»): переводим null → физика
    SKIP = {"пролетать", "прилетать"}  # агент сам счёл сомнительными
    flips = 0
    for f in sorted(HERE.glob("recheck_*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = LINE.match(line.strip())
            if m and m.group(2) != "null" and m.group(1) not in SKIP:
                final[m.group(1)] = [int(x) for x in m.group(2).split()]
                flips += 1
    print(f"Второй проход: переведено в физику {flips}")

    n_dup = sum(1 for w in votes if len(votes[w]) > 1)
    phys = sum(v is not None for v in final.values())
    print(f"Слов размечено: {len(votes)}, битых строк: {bad}")
    print(f"Дублей: {n_dup} (ожидалось {len(dups)})")
    print(f"  согласие «физика / не физика»: {agree_kind}/{n_dup} = {agree_kind / max(n_dup, 1):.0%}")
    if diffs:
        print(f"  оба сказали «физика»: {both_phys}; расхождение ≤ 2 уровней: {agree_vals}; "
              f"среднее макс. расхождение {sum(diffs) / len(diffs):.2f}")
    print(f"  выброшено спорных: {dropped}")
    print(f"Итог: физических {phys}, нефизических {len(final) - phys}")

    with (HERE / "labels.tsv").open("w", encoding="utf-8") as fh:
        for w in sorted(final):
            v = final[w]
            fh.write(f"{w}\t{'null' if v is None else ' '.join(map(str, v))}\n")
    print(f"-> {HERE / 'labels.tsv'}")


if __name__ == "__main__":
    main()
