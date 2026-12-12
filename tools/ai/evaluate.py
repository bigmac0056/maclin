"""Проверка обученной модели на отложенных словах (data/valid.jsonl).

Запуск:  .venv/bin/python -I evaluate.py [путь_к_адаптеру]
Метрики:
  - формат: ответ — 6 цифр или «?»;
  - физика/не физика: правильно ли модель отличила нефизическое слово;
  - средняя ошибка в уровнях (0–9) по каждому параметру для физических слов.
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

HERE = Path(__file__).resolve().parent
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "adapters")
NEUTRAL = [5, 4, 3, 1, 9, 4]  # «ничего не меняется» = слово не про физику
NAMES = ["масса", "трение", "темп.", "упруг.", "грав.", "размер"]


def parse(text):
    text = text.strip()
    if text == "?":
        return "?"
    parts = text.split()
    if len(parts) == 6 and all(p.isdigit() and len(p) == 1 for p in parts):
        return [int(p) for p in parts]
    return None


def main():
    model, tok = load(str(HERE / "models/qwen2.5-0.5b-instruct"), adapter_path=ADAPTER)
    rows = [json.loads(l) for l in (HERE / "data/valid.jsonl").read_text(encoding="utf-8").splitlines()]
    ok_format = ok_kind = 0
    errs = [0.0] * 6
    n_phys = 0
    shown = 0
    t0 = time.time()
    for r in rows:
        msgs = r["messages"][:2]
        want = parse(r["messages"][2]["content"])
        if want == NEUTRAL:
            want = "?"
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt=prompt, max_tokens=12, verbose=False)
        got = parse(out)
        if got == NEUTRAL:
            got = "?"
        ok_format += got is not None
        ok_kind += (got == "?") == (want == "?") and got is not None
        if want != "?" and isinstance(got, list):
            n_phys += 1
            for i in range(6):
                errs[i] += abs(got[i] - want[i])
        if shown < 12 and isinstance(want, list):
            print(f"  {msgs[1]['content']:20} нужно {' '.join(map(str, want))}  модель {out.strip()}")
            shown += 1
    dt = (time.time() - t0) / len(rows)
    n = len(rows)
    print(f"Примеров: {n}, среднее время ответа (MLX, GPU): {dt * 1000:.0f} мс")
    print(f"Правильный формат: {ok_format / n:.1%}")
    print(f"Физика/не физика угадана: {ok_kind / n:.1%}")
    if n_phys:
        print("Средняя ошибка в уровнях 0–9:", ", ".join(f"{NAMES[i]} {errs[i] / n_phys:.2f}" for i in range(6)))


if __name__ == "__main__":
    mx.random.seed(0)
    main()
