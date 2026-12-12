//! Поиск «ввод игрока → физика» для игры. Повторяет эталон `tools/dictionary/lookup.py` шаг в шаг
//! (сверено скриптом `parity.py`).
//!
//! ```ignore
//! let lk = lookup_rs::Lookup::from_strs(
//!     include_str!("../assets/words.json"),
//!     include_str!("../assets/not_physical.txt"),
//!     include_str!("../assets/char_model.json"),
//! ).unwrap();
//! match lk.lookup("очень горячий") {
//!     lookup_rs::Answer::Physics { values, .. } => { /* масса, трение, темп., упругость, гравитация, размер */ }
//!     lookup_rs::Answer::Unknown(_) => { /* «такого слова в учебнике нет», чернила не тратить */ }
//! }
//! ```
//!
//! Все операции со строками — по символам (`char`), не по байтам: русские буквы занимают 2 байта.

use serde::Deserialize;
use std::collections::{HashMap, HashSet};

/// [масса, трение, температура, упругость, гравитация, размер]
pub type Values = [f64; 6];

pub const NEUTRAL: Values = [1.0, 0.5, 20.0, 0.1, 1.0, 1.0];
const MAX_LEN: usize = 40;
const INTENSIFIERS: &[&str] = &["очень", "супер", "слишком", "ультра", "мега", "сильно"];
const FILLERS: &[&str] = &["как", "будто", "словно"];
const PREFIXES: &[&str] = &["пере", "при", "под", "рас", "раз", "обо", "об", "за", "по", "на", "о"];
const E_HARD: &[&str] = &["ый", "ая", "ое", "ые", "ого", "ой", "ую", "ым", "ом", "ых", "ыми"];
const E_SOFT: &[&str] = &[
    "ий", "ая", "ое", "ие", "ого", "ой", "ую", "им", "ом", "их", "ими", "ем", "ее", "его", "ей", "яя", "юю",
];
const ENDINGS: &[&str] = &["ый", "ий", "ой", "овый", "евый", "ный", "яной", "а", "я", "ь", ""];

/// Откуда взялся ответ (для отладки и логов плейтеста).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Dictionary,
    Strip,
    Typo,
    Neural,
    DeepStrip,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Dictionary => "словарь",
            Source::Strip => "срезка",
            Source::Typo => "опечатка",
            Source::Neural => "нейросеть",
            Source::DeepStrip => "глубокая срезка",
        }
    }
}

/// Почему слово не понято.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Empty,
    Negation,
    TooLong,
    NotPhysical,
    Unknown,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Reason::Empty => "пусто",
            Reason::Negation => "не-X",
            Reason::TooLong => "длинное",
            Reason::NotPhysical => "нефизическое",
            Reason::Unknown => "не знаю",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    Physics { values: Values, source: Source },
    Unknown(Reason),
}

// ---------------------------------------------------------------- шкала

fn lin(x: f64, lo: f64, hi: f64) -> f64 {
    (x - lo) / (hi - lo)
}

fn encode(v: &Values) -> [f64; 6] {
    let [m, f, t, b, g, s] = *v;
    [
        lin(m.ln(), 0.05f64.ln(), 10f64.ln()),
        lin(f, 0.0, 1.0),
        if t <= 20.0 { lin(t, -100.0, 20.0) / 3.0 } else { (3.0 + lin(t, 20.0, 1000.0) * 6.0) / 9.0 },
        lin(b, 0.0, 1.0),
        lin(g, -1.0, 1.0),
        lin(s.ln(), 0.25f64.ln(), 4f64.ln()),
    ]
}

fn decode(x: &[f64; 6]) -> Values {
    let c: Vec<f64> = x.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    [
        (0.05f64.ln() + c[0] * (10f64.ln() - 0.05f64.ln())).exp(),
        c[1],
        if c[2] <= 1.0 / 3.0 { -100.0 + c[2] * 3.0 * 120.0 } else { 20.0 + (c[2] * 9.0 - 3.0) / 6.0 * 980.0 },
        c[3],
        -1.0 + c[4] * 2.0,
        (0.25f64.ln() + c[5] * (4f64.ln() - 0.25f64.ln())).exp(),
    ]
}

/// Умножить отклонение от нейтрали на `k` (в шкале 0..1).
pub fn scale(v: &Values, k: f64) -> Values {
    let n = encode(&NEUTRAL);
    let x = encode(v);
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = n[i] + (x[i] - n[i]) * k;
    }
    decode(&out)
}

// ---------------------------------------------------------------- утилиты

fn normalize(text: &str) -> String {
    let t: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c == 'ё' { 'е' } else { c })
        .filter(|&c| ('а'..='я').contains(&c) || c == '-' || c == ' ')
        .collect();
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn nchars(s: &str) -> usize {
    s.chars().count()
}

fn levenshtein(a: &[char], b: &[char], limit: usize) -> usize {
    if a.len().abs_diff(b.len()) > limit {
        return limit + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + usize::from(ca != cb));
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

// ---------------------------------------------------------------- нейросеть по буквам

#[derive(Deserialize)]
struct CharModelJson {
    n_min: usize,
    n_max: usize,
    root_n: [usize; 2],
    neutral_enc: [f64; 6],
    ngrams: HashMap<String, usize>,
    roots: Vec<String>,
    phys_suffixes: Vec<String>,
    emb: Vec<Vec<f64>>,
    l1_w: Vec<Vec<f64>>,
    l1_b: Vec<f64>,
    delta_w: Vec<Vec<f64>>,
    delta_b: Vec<f64>,
    pl_w: Vec<Vec<f64>>,
    pl_b: Vec<f64>,
    phys_w: Vec<f64>,
    phys_b: f64,
}

struct CharModel {
    m: CharModelJson,
    roots: HashSet<String>,
    suffixes: HashSet<String>,
}

fn grams(w: &[char], lo: usize, hi: usize) -> Vec<String> {
    let mut out = Vec::new();
    for n in lo..=hi {
        if w.len() >= n {
            for i in 0..=w.len() - n {
                out.push(w[i..i + n].iter().collect());
            }
        }
    }
    out
}

fn dense(w: &[Vec<f64>], b: &[f64], x: &[f64], relu: bool) -> Vec<f64> {
    w.iter()
        .zip(b)
        .map(|(row, bb)| {
            let o = row.iter().zip(x).map(|(a, c)| a * c).sum::<f64>() + bb;
            if relu { o.max(0.0) } else { o }
        })
        .collect()
}

impl CharModel {
    fn mean(&self, ids: &[usize]) -> Vec<f64> {
        let dim = self.m.emb[0].len();
        let mut v = vec![0.0; dim];
        for &i in ids {
            for (a, x) in v.iter_mut().zip(&self.m.emb[i]) {
                *a += x;
            }
        }
        if !ids.is_empty() {
            v.iter_mut().for_each(|a| *a /= ids.len() as f64);
        }
        v
    }

    fn predict(&self, word: &str) -> Option<Values> {
        let w: Vec<char> = format!("<{word}>").chars().collect();
        let [lo, hi] = self.m.root_n;
        if !grams(&w, lo, hi).iter().any(|g| self.roots.contains(g)) {
            return None;
        }
        let gs: Vec<String> =
            grams(&w, self.m.n_min, self.m.n_max).into_iter().filter(|g| self.m.ngrams.contains_key(g)).collect();
        if gs.is_empty() {
            return None;
        }
        let all: Vec<usize> = gs.iter().map(|g| self.m.ngrams[g]).collect();
        let root: Vec<usize> = gs.iter().filter(|g| !self.suffixes.contains(*g)).map(|g| self.m.ngrams[g]).collect();
        let h = dense(&self.m.l1_w, &self.m.l1_b, &self.mean(&all), true);
        let hr = dense(&self.m.pl_w, &self.m.pl_b, &self.mean(&root), true);
        let z = self.m.phys_w.iter().zip(&hr).map(|(a, c)| a * c).sum::<f64>() + self.m.phys_b;
        let p = 1.0 / (1.0 + (-z).exp());
        if p < 0.5 {
            return None;
        }
        let d = dense(&self.m.delta_w, &self.m.delta_b, &h, false);
        let mut x = [0.0; 6];
        for k in 0..6 {
            x[k] = self.m.neutral_enc[k] + p * d[k];
        }
        Some(decode(&x))
    }
}

// ---------------------------------------------------------------- поиск

pub struct Lookup {
    words: HashMap<String, Values>,
    not_phys: HashSet<String>,
    /// длина в символах -> кандидаты для опечаток (порядок как в эталоне)
    by_len: HashMap<usize, Vec<(Vec<char>, String)>>,
    char_model: CharModel,
    rules: Vec<(Vec<&'static str>, Vec<&'static str>, f64)>,
}

impl Lookup {
    /// Создать из содержимого файлов (удобно с `include_str!`).
    pub fn from_strs(words_json: &str, not_physical_txt: &str, char_model_json: &str) -> Result<Self, String> {
        let raw: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(words_json).map_err(|e| format!("words.json: {e}"))?;
        let mut words = HashMap::with_capacity(raw.len());
        let mut order = Vec::with_capacity(raw.len());
        for (k, v) in raw {
            let arr: Values = serde_json::from_value(v).map_err(|e| format!("words.json[{k}]: {e}"))?;
            order.push(k.clone());
            words.insert(k, arr);
        }
        let mut np: Vec<String> = not_physical_txt.split_whitespace().map(String::from).collect();
        np.sort();
        np.dedup();
        let mut by_len: HashMap<usize, Vec<(Vec<char>, String)>> = HashMap::new();
        for w in order.iter().chain(np.iter()) {
            let c: Vec<char> = w.chars().collect();
            by_len.entry(c.len()).or_default().push((c, w.clone()));
        }
        let m: CharModelJson = serde_json::from_str(char_model_json).map_err(|e| format!("char_model.json: {e}"))?;
        let char_model = CharModel {
            roots: m.roots.iter().cloned().collect(),
            suffixes: m.phys_suffixes.iter().cloned().collect(),
            m,
        };
        let mut e_all: Vec<&str> = E_HARD.to_vec();
        e_all.extend(E_SOFT.iter().filter(|e| !E_HARD.contains(e)));
        let rules = vec![
            (vec!["еньк", "оньк"], E_SOFT.to_vec(), 0.8),
            (vec!["ющ", "ущ", "ящ", "ащ"], E_SOFT.to_vec(), 1.2),
            (vec!["ейш", "айш"], E_SOFT.to_vec(), 1.2),
            (vec!["оват", "еват"], E_HARD.to_vec(), 0.6),
            (vec!["вш", "ш"], E_SOFT.to_vec(), 1.0),
            (vec!["енн", "нн", "т"], E_HARD.to_vec(), 1.0),
            (vec!["ист", "ит"], E_HARD.to_vec(), 0.9),
            (vec![""], e_all, 1.0),
        ];
        Ok(Lookup { words, not_phys: np.into_iter().collect(), by_len, char_model, rules })
    }

    /// Загрузить из папки assets (для инструментов; в игре удобнее `from_strs` + `include_str!`).
    pub fn from_dir(dir: &std::path::Path) -> Result<Self, String> {
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{f}: {e}"));
        Self::from_strs(&read("words.json")?, &read("not_physical.txt")?, &read("char_model.json")?)
    }

    /// (основа, множитель) по правилам суффиксов.
    fn stems(&self, w: &str) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        let n = nchars(w);
        for (cores, ends, k) in &self.rules {
            for c in cores {
                for e in ends {
                    let tail = format!("{c}{e}");
                    let tl = nchars(&tail);
                    if w.ends_with(&tail) && n >= tl + 3 {
                        // ends_with по байтам совпадает с концом строки, поэтому срез корректен
                        out.push((w[..w.len() - tail.len()].to_string(), *k));
                    }
                }
            }
        }
        out
    }

    fn light_strip(&self, w: &str) -> Option<(String, f64, bool)> {
        let mut heads = vec![w.to_string()];
        for p in PREFIXES {
            if w.starts_with(p) && nchars(w) >= nchars(p) + 4 {
                heads.push(w[p.len()..].to_string());
            }
        }
        for head in &heads {
            for (stem, k) in self.stems(head) {
                for e in ENDINGS {
                    let cand = format!("{stem}{e}");
                    if cand == w || nchars(&cand) < 3 {
                        continue;
                    }
                    if self.words.contains_key(&cand) {
                        return Some((cand, k, true));
                    }
                    if self.not_phys.contains(&cand) {
                        return Some((cand, k, false));
                    }
                }
            }
        }
        None
    }

    fn deep_strip(&self, w: &str) -> Option<(String, f64)> {
        for (stem, k) in self.stems(w) {
            let sc: Vec<char> = stem.chars().collect();
            for cut in 1..=3 {
                if sc.len() < cut + 5 {
                    break;
                }
                let s: String = sc[..sc.len() - cut].iter().collect();
                for e in ENDINGS {
                    let cand = format!("{s}{e}");
                    if self.words.contains_key(&cand) {
                        return Some((cand, k));
                    }
                }
            }
        }
        None
    }

    fn fuzzy(&self, w: &str) -> Option<&str> {
        let wc: Vec<char> = w.chars().collect();
        let n = wc.len();
        if n < 5 {
            return None;
        }
        let lim = if n < 10 { 1 } else { 2 };
        let mut best: Option<(usize, &str)> = None;
        for len in n - lim..=n + lim {
            if let Some(list) = self.by_len.get(&len) {
                for (cc, s) in list {
                    let d = levenshtein(&wc, cc, lim);
                    if d <= lim && best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, s.as_str()));
                    }
                }
            }
        }
        best.map(|(_, s)| s)
    }

    /// Главная функция: ввод игрока → физика или «не знаю».
    pub fn lookup(&self, text: &str) -> Answer {
        let t = normalize(text);
        let mut word: Option<&str> = None;
        let mut boost = 1.0;
        for tok in t.split(' ').filter(|s| !s.is_empty()) {
            if tok == "не" {
                return Answer::Unknown(Reason::Negation);
            }
            if INTENSIFIERS.contains(&tok) {
                boost *= 1.5;
            } else if !FILLERS.contains(&tok) {
                word = Some(tok);
            }
        }
        let Some(word) = word else { return Answer::Unknown(Reason::Empty) };
        if nchars(word) > MAX_LEN {
            return Answer::Unknown(Reason::TooLong);
        }
        let hit = |v: Values, source: Source| Answer::Physics {
            values: if boost != 1.0 { scale(&v, boost) } else { v },
            source,
        };

        if let Some(v) = self.words.get(word) {
            return hit(*v, Source::Dictionary);
        }
        if self.not_phys.contains(word) {
            return Answer::Unknown(Reason::NotPhysical);
        }
        if let Some((base, k, phys)) = self.light_strip(word) {
            if !phys {
                return Answer::Unknown(Reason::NotPhysical);
            }
            return hit(scale(&self.words[&base], k), Source::Strip);
        }
        if let Some(fz) = self.fuzzy(word) {
            if self.not_phys.contains(fz) {
                return Answer::Unknown(Reason::NotPhysical);
            }
            return hit(self.words[fz], Source::Typo);
        }
        if let Some(v) = self.char_model.predict(word) {
            return hit(v, Source::Neural);
        }
        if let Some((base, k)) = self.deep_strip(word) {
            return hit(scale(&self.words[&base], k), Source::DeepStrip);
        }
        Answer::Unknown(Reason::Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lk() -> Lookup {
        Lookup::from_dir(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")).unwrap()
    }

    fn physics(a: &Answer) -> Option<Values> {
        match a {
            Answer::Physics { values, .. } => Some(*values),
            Answer::Unknown(_) => None,
        }
    }

    #[test]
    fn known_answers() {
        let l = lk();
        assert!(physics(&l.lookup("свинцовый")).unwrap()[0] > 5.0);
        assert!(physics(&l.lookup("ледяной")).unwrap()[2] < 0.0);
        assert!(physics(&l.lookup("свинцовенький")).unwrap()[0] > 3.0);
        assert_eq!(l.lookup("грустный"), Answer::Unknown(Reason::NotPhysical));
        assert_eq!(l.lookup("грустненькая"), Answer::Unknown(Reason::NotPhysical));
        assert_eq!(l.lookup("не горячий"), Answer::Unknown(Reason::Negation));
        assert_eq!(l.lookup("hello"), Answer::Unknown(Reason::Empty));
        let hot = physics(&l.lookup("горячий")).unwrap()[2];
        let very = physics(&l.lookup("очень горячий")).unwrap()[2];
        assert!(very > hot);
    }

    /// Стресс: любые строки (эмодзи, иероглифы, управляющие символы, очень длинные) — без паники.
    #[test]
    fn never_panics() {
        let l = lk();
        let pool: Vec<char> = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАЯЁ- \t\n!?.,0123456789abcXYZ🔥😀你好ß\u{0}\u{301}"
            .chars()
            .collect();
        let mut seed: u64 = 42;
        for i in 0..10_000 {
            let len = (i % 60) + if i % 997 == 0 { 5000 } else { 0 };
            let s: String = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    pool[(seed >> 33) as usize % pool.len()]
                })
                .collect();
            let _ = l.lookup(&s);
        }
        for s in ["", " ", "🔥", "\u{0}", &"ж".repeat(100_000), "о", "ооо", "пере", "-----"] {
            let _ = l.lookup(s);
        }
    }
}
