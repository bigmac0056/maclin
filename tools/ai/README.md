# ИИ для незнакомых слов

Если слова нет в `assets/words.json`, игра спрашивает **нашу маленькую нейросеть** `assets/char_model.json`.
Она читает слово по кускам букв и понимает то, чего нет в словаре:
«свинцовенький» → тяжёлый, «ледянющий» → холодный и скользкий, «раскалённенький» → горячий,
«резинистый» → упругий, «юридический» → ничего (не про физику).

- Размер: 6,3 МБ (0,9 МБ в сжатом билде). Ответ — микросекунды, без интернета, без видеокарты.
- Обучение — 25 секунд на Mac: `.venv/bin/python -I char_model.py`.
- Отвечает **только числами** — никаких иероглифов и чужих языков, текст она в принципе не пишет.

## Как модель устроена (для кода в игре)

`char_model.json`:
```
n_min, n_max      — длины кусков букв (2..5)
ngrams            — {"<св": 17, "свин": 342, ...}  кусок → номер строки в emb
emb               — [[32 числа], ...]   строка 0 — пустая
l1_w [64][32], l1_b [64], l2_w [6][64], l2_b [6]
neutral           — [5,4,3,1,9,4]  «ничего не меняется»
```

Предсказание:
1. `w = "<" + слово.lower().replace('ё','е') + ">"`
2. все куски `w[i..i+n]` для n = 2..5; берём те, что есть в `ngrams`
3. `v` = среднее строк `emb` для этих кусков (32 числа)
4. `h = relu(l1_w · v + l1_b)` (64 числа)
5. `out = l2_w · h + l2_b` (6 чисел) → уровни `round(out * 9)`, обрезать в 0..9
6. если все уровни в пределах ±1 от `neutral` → «такого слова в учебнике нет»
7. уровни → физические значения: формула `from_levels` в `levels.py`

```rust
fn predict(m: &CharModel, word: &str) -> Option<[u8; 6]> {
    let w: Vec<char> = format!("<{}>", word.to_lowercase().replace('ё', "е")).chars().collect();
    let mut v = [0f32; 32];
    let mut cnt = 0.0;
    for n in m.n_min..=m.n_max {
        for i in 0..w.len().saturating_sub(n - 1) {
            let g: String = w[i..i + n].iter().collect();
            if let Some(&id) = m.ngrams.get(&g) {
                for (a, b) in v.iter_mut().zip(&m.emb[id]) { *a += b; }
                cnt += 1.0;
            }
        }
    }
    if cnt == 0.0 { return None; }
    v.iter_mut().for_each(|a| *a /= cnt);
    let h: Vec<f32> = (0..m.l1_b.len())
        .map(|j| (m.l1_w[j].iter().zip(&v).map(|(a, b)| a * b).sum::<f32>() + m.l1_b[j]).max(0.0))
        .collect();
    let mut lv = [0u8; 6];
    for k in 0..6 {
        let o = m.l2_w[k].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>() + m.l2_b[k];
        lv[k] = (o * 9.0).round().clamp(0.0, 9.0) as u8;
    }
    let neutral = lv.iter().zip(&m.neutral).all(|(a, b)| (*a as i32 - *b as i32).abs() <= 1);
    if neutral { None } else { Some(lv) }
}
```

## Почему не Qwen

Пробовали дообучить Qwen2.5-0.5B (LoRA, 3 попытки, данные те же). Скорость была отличная
(284 МБ, ~0,15 с на CPU), но модель так и не научилась связывать слово с физикой:
отвечала «средним» ответом на всё. Своя модель по буквам точнее, в 300 раз меньше и мгновенная.
Скрипты (`make_dataset.py`, `lora.yaml`, `evaluate.py`, `digits.gbnf`) оставлены — можно вернуться.

## Файлы

| Файл | Что |
|---|---|
| `char_model.py` | обучение и экспорт модели по буквам |
| `levels.py` | физика ↔ уровни 0–9 (`to_levels`, `from_levels`) |
| `make_dataset.py` | данные из словаря → `data/*.jsonl` |
| `data/` | обучающие (3893) и проверочные (315) примеры |
| `lora.yaml`, `evaluate.py`, `digits.gbnf` | эксперимент с Qwen |
