//! Утилита для проверки: читает слова построчно из stdin, печатает
//! `слово<TAB>источник<TAB>6 чисел` или `слово<TAB>причина<TAB>-`.
//!
//!     cargo run --release -- ../../assets < words.txt

use lookup_rs::{Answer, Lookup};
use std::io::{BufRead, Write};

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "../../assets".into());
    let t0 = std::time::Instant::now();
    let lk = Lookup::from_dir(std::path::Path::new(&dir)).expect("не удалось загрузить assets");
    eprintln!("загрузка: {:?}", t0.elapsed());
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    let t1 = std::time::Instant::now();
    let mut n = 0;
    for line in stdin.lock().lines() {
        let line = line.unwrap_or_default();
        n += 1;
        match lk.lookup(&line) {
            Answer::Physics { values, source } => {
                let v: Vec<String> = values.iter().map(|x| format!("{x:.6}")).collect();
                writeln!(out, "{line}\t{}\t{}", source.name(), v.join(" ")).unwrap();
            }
            Answer::Unknown(r) => writeln!(out, "{line}\t{}\t-", r.name()).unwrap(),
        }
    }
    if n > 0 {
        eprintln!("{n} слов за {:?} ({:?} на слово)", t1.elapsed(), t1.elapsed() / n);
    }
}
