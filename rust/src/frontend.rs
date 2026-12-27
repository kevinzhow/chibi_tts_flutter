//! Pure-Rust Japanese frontend ported faithfully from `chibi-runtime/js/frontend.js`
//! and `chibi-runtime/js/tts.mjs`.
use std::collections::{HashMap, HashSet};

const PAD: &str = "<pad>";
const BOS: &str = "<bos>";
const EOS: &str = "<eos>";
const SP: &str = "<sp>";
const UNK: &str = "<unk>";

const HIGH: u8 = 2;
const FALL: u8 = 3;

const ENDS: &str = "。．！？!?…";
const OPENING: &str = "「『（(【〈《“‘";
const CLOSING: &str = "」』）)】〉》\"'”’";

fn is_punctuation(s: &str) -> bool {
    matches!(s, "_" | "?" | "!")
}

fn is_final(s: &str) -> bool {
    matches!(s, "_" | "?" | "!" | "<eos>")
}

fn is_mora_end(s: &str) -> bool {
    matches!(s, "a" | "i" | "u" | "e" | "o" | "A" | "I" | "U" | "E" | "O" | "N" | "cl")
}

fn is_voiceless_onset(s: &str) -> bool {
    matches!(
        s,
        "k" | "s" | "t" | "h" | "p" | "f" | "sh" | "ch" | "ts" | "ky" | "hy" | "py" | "fy" | "ty" | "kw"
    )
}

fn is_fricative(s: &str) -> bool {
    matches!(s, "s" | "sh" | "h" | "f" | "hy" | "fy")
}

fn is_space(c: char) -> bool {
    c.is_whitespace() || c == '\u{FEFF}'
}

fn is_decimal_digit(c: char) -> bool {
    c.is_ascii_digit() || ('\u{FF10}'..='\u{FF19}').contains(&c)
}

fn has_letter_or_number(s: &str) -> bool {
    s.chars().any(|c| c.is_alphabetic() || c.is_numeric())
}

fn collapse_spaces(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_space = false;
    for c in line.chars() {
        if is_space(c) {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(c);
            in_space = false;
        }
    }
    out.trim().to_string()
}

fn is_decimal_point(chars: &[char], i: usize) -> bool {
    chars[i] == '．'
        && i > 0
        && i + 1 < chars.len()
        && is_decimal_digit(chars[i - 1])
        && is_decimal_digit(chars[i + 1])
}

/// Split Japanese text into sentences, matching `frontend.js`'s `sentences()`.
pub fn sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for line in text.split(['\r', '\n']) {
        let collapsed = collapse_spaces(line);
        let chars: Vec<char> = collapsed.chars().collect();
        let mut current = String::new();
        let mut depth: usize = 0;
        let mut ended = false;
        for (i, &ch) in chars.iter().enumerate() {
            if ended && (CLOSING.contains(ch) || ENDS.contains(ch)) {
                if let Some(last) = parts.last_mut() {
                    last.push(ch);
                }
                continue;
            }
            ended = false;
            current.push(ch);
            if OPENING.contains(ch) {
                depth += 1;
            } else if CLOSING.contains(ch) && depth > 0 {
                depth -= 1;
            } else if ENDS.contains(ch) && depth == 0 && !is_decimal_point(&chars, i) {
                parts.push(std::mem::take(&mut current));
                ended = true;
            }
        }
        if !current.trim().is_empty() {
            parts.push(current);
        }
    }

    let mut merged: Vec<String> = Vec::new();
    for part in parts {
        if !merged.is_empty() && !has_letter_or_number(&part) {
            merged.last_mut().unwrap().push_str(&part);
        } else {
            merged.push(part);
        }
    }

    merged
        .into_iter()
        .filter(|part| has_letter_or_number(part))
        .map(|part| part.trim().to_string())
        .collect()
}

/// Append `。` when `text` ends without a terminal mark, matching `frontend.js`'s `finished()`.
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(is_space);
    if body.is_empty() {
        return text.to_string();
    }
    let chars: Vec<char> = body.chars().collect();
    let mut end = chars.len();
    while end > 0 && CLOSING.contains(chars[end - 1]) {
        end -= 1;
    }
    if end > 0 {
        let last = chars[end - 1];
        if ENDS.contains(last) || matches!(last, '、' | '，' | ',') {
            return text.to_string();
        }
    }
    format!("{body}。")
}

/// Split an overlong sentence at clause punctuation or into two character halves,
/// matching `frontend.js`'s `shorter()`.
pub fn shorter(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut start = 0;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '、' | '，' | ',' | '；' | ';' | '：' | ':') {
            let end = idx + ch.len_utf8();
            if end > start {
                pieces.push(text[start..end].to_string());
            }
            start = end;
        }
    }
    if start < text.len() {
        pieces.push(text[start..].to_string());
    }
    if pieces.len() > 1 {
        return pieces;
    }

    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 {
        return Vec::new();
    }
    let half = chars.len().div_ceil(2);
    vec![
        chars[..half].iter().collect(),
        chars[half..].iter().collect(),
    ]
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInput {
    pub symbols: Vec<String>,
    pub ids: Vec<usize>,
    pub stress: Vec<usize>,
    pub unknown: Vec<String>,
}

pub struct Frontend {
    id_map: HashMap<String, usize>,
    phones: HashSet<String>,
    unk_id: usize,
}

impl Frontend {
    pub fn new(symbols: &[String]) -> Result<Self, String> {
        let id_map: HashMap<String, usize> = symbols
            .iter()
            .enumerate()
            .map(|(idx, sym)| (sym.clone(), idx))
            .collect();
        let unk_id = *id_map
            .get(UNK)
            .ok_or_else(|| format!("model symbol inventory lacks {UNK}"))?;
        let phones = symbols
            .iter()
            .filter(|s| {
                let sym = s.as_str();
                !matches!(sym, PAD | BOS | EOS | SP | UNK) && !is_punctuation(sym)
            })
            .cloned()
            .collect();
        Ok(Self {
            id_map,
            phones,
            unk_id,
        })
    }

    /// Validate layer-1 `ja-l1-1` input and convert it into model token ids and stress marks,
    /// applying rule `devoice-v2` and adapting pitch levels for `pitch_values`.
    pub fn from_layer1(
        &self,
        layer_symbols: &[String],
        pitch: &[u8],
        pitch_values: usize,
    ) -> Result<Option<ModelInput>, String> {
        if layer_symbols.len() != pitch.len() {
            return Err(format!(
                "layer 1 needs as many pitch values as symbols; got {} symbols and {} pitch values",
                layer_symbols.len(),
                pitch.len()
            ));
        }
        if layer_symbols.is_empty() {
            return Ok(None);
        }
        if layer_symbols.first().map(String::as_str) != Some(BOS)
            || layer_symbols.last().map(String::as_str) != Some(EOS)
        {
            return Err("layer 1 must start with <bos> and end with <eos>".into());
        }
        if let Some(&wrong) = pitch.iter().find(|&&v| v > FALL) {
            return Err(format!(
                "layer 1 has pitch value {wrong}; expected 0, 1, 2 or 3"
            ));
        }

        let mut unknown = Vec::new();
        let mut named = Vec::with_capacity(layer_symbols.len());
        let mut has_pronounceable = false;
        for sym in layer_symbols {
            if self.id_map.contains_key(sym) {
                if self.phones.contains(sym) || sym == UNK {
                    has_pronounceable = true;
                }
                named.push(sym.clone());
            } else {
                unknown.push(sym.clone());
                has_pronounceable = true;
                named.push(UNK.to_string());
            }
        }
        if !has_pronounceable {
            return Ok(None);
        }

        let devoiced = self.devoice(&named, pitch);
        let stress: Vec<usize> = if pitch_values == 4 {
            pitch.iter().map(|&p| p as usize).collect()
        } else {
            pitch
                .iter()
                .map(|&p| if p == FALL { HIGH as usize } else { p as usize })
                .collect()
        };
        let ids: Vec<usize> = devoiced
            .iter()
            .map(|s| self.id_map.get(s).copied().unwrap_or(self.unk_id))
            .collect();

        Ok(Some(ModelInput {
            symbols: devoiced,
            ids,
            stress,
            unknown,
        }))
    }

    /// Rule `devoice-v2` ported line-for-line from `frontend.js`.
    pub fn devoice(&self, symbols: &[String], stress: &[u8]) -> Vec<String> {
        struct Mora<'a> {
            onset: Vec<&'a str>,
            end: usize,
            pitch: u8,
            after: &'a str,
        }

        let mut morae: Vec<Mora<'_>> = Vec::new();
        let mut onset: Vec<&str> = Vec::new();
        for (i, sym) in symbols.iter().enumerate() {
            let s = sym.as_str();
            if s == SP || s == EOS || is_punctuation(s) {
                if let Some(last) = morae.last_mut()
                    && (last.after.is_empty() || last.after == SP)
                {
                    last.after = s;
                }
                continue;
            }
            if is_mora_end(s) {
                morae.push(Mora {
                    onset: std::mem::take(&mut onset),
                    end: i,
                    pitch: stress[i],
                    after: "",
                });
            } else if self.phones.contains(s) {
                onset.push(s);
            }
        }

        let mut out = symbols.to_vec();
        let mut done = vec![false; morae.len()];

        let candidate = |m: &Mora<'_>, out: &[String]| -> bool {
            let vowel = out[m.end].as_str();
            (vowel == "i" || vowel == "u")
                && m.onset
                    .last()
                    .is_some_and(|&o| is_voiceless_onset(o))
        };

        let can_go = |k: usize, out: &[String]| -> bool {
            let m = &morae[k];
            if is_final(m.after) || k + 1 == morae.len() {
                return m.onset.last().copied() == Some("s") && out[m.end] == "u";
            }
            let next = &morae[k + 1];
            m.pitch != FALL
                && symbols[next.end] != "cl"
                && next.onset.first().is_some_and(|&o| is_voiceless_onset(o))
        };

        let mut k = 0;
        while k < morae.len() {
            if !candidate(&morae[k], &out) || (k > 0 && done[k - 1]) || !can_go(k, &out) {
                k += 1;
                continue;
            }
            if k + 1 < morae.len() {
                let next = &morae[k + 1];
                if !is_final(morae[k].after)
                    && next.onset.first().is_some_and(|&o| is_fricative(o))
                    && candidate(next, &out)
                    && can_go(k + 1, &out)
                {
                    done[k + 1] = true;
                    k += 2;
                    continue;
                }
            }
            done[k] = true;
            k += 1;
        }

        for (j, m) in morae.iter().enumerate() {
            if done[j] {
                out[m.end] = out[m.end].to_ascii_uppercase();
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_inventory() -> Vec<String> {
        [
            "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!", "a", "i", "u", "e", "o",
            "A", "I", "U", "E", "O", "N", "cl", "k", "g", "s", "z", "t", "d", "n", "h", "b", "p",
            "m", "y", "r", "w", "f", "v", "sh", "j", "ch", "ts", "ky", "gy", "ny", "hy", "by",
            "py", "my", "ry", "fy", "ty", "dy", "kw", "gw",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    #[test]
    fn sentences_handles_japanese_punctuation_quotes_and_decimals() {
        assert_eq!(
            sentences("こんにちは。元気ですか？「行こう！」と言った。"),
            vec!["こんにちは。", "元気ですか？", "「行こう！」と言った。"]
        );
        assert_eq!(
            sentences("今日は１．５キロ歩いた。すごい！？"),
            vec!["今日は１．５キロ歩いた。", "すごい！？"]
        );
        assert_eq!(
            sentences("一行目\n\n二行目。"),
            vec!["一行目", "二行目。"]
        );
        assert_eq!(sentences("。。。"), Vec::<String>::new());
    }

    #[test]
    fn finished_adds_period_unless_terminal_or_comma() {
        assert_eq!(finished("こんにちは"), "こんにちは。");
        assert_eq!(finished("こんにちは。"), "こんにちは。");
        assert_eq!(finished("元気ですか？"), "元気ですか？");
        assert_eq!(finished("「行こう！」"), "「行こう！」");
        assert_eq!(finished("「行こう」"), "「行こう」。");
        assert_eq!(finished("えーと、"), "えーと、");
        assert_eq!(finished("   "), "   ");
    }

    #[test]
    fn shorter_splits_at_clause_marks_then_halves() {
        assert_eq!(
            shorter("朝起きて、顔を洗って、出かけた。"),
            vec!["朝起きて、", "顔を洗って、", "出かけた。"]
        );
        assert_eq!(shorter("あいうえお"), vec!["あいう", "えお"]);
        assert_eq!(shorter("あ"), Vec::<String>::new());
    }

    #[test]
    fn devoice_v2_matches_japanese_rules() {
        let fe = Frontend::new(&test_inventory()).unwrap();

        // "desu" at sentence end -> "d e s U"
        let syms: Vec<String> = ["<bos>", "d", "e", "s", "u", "_", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let pitch = [0, 2, 2, 1, 1, 0, 0];
        let out = fe.from_layer1(&syms, &pitch, 4).unwrap().unwrap();
        assert_eq!(out.symbols, ["<bos>", "d", "e", "s", "U", "_", "<eos>"]);
        assert_eq!(out.stress, vec![0, 2, 2, 1, 1, 0, 0]);

        // "kiku" with fall on "ki" (pitch 3) does NOT devoice "i"
        let syms_fall: Vec<String> = ["<bos>", "k", "i", "k", "u", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let pitch_fall = [0, 3, 3, 1, 1, 0];
        let out_fall = fe.from_layer1(&syms_fall, &pitch_fall, 4).unwrap().unwrap();
        assert_eq!(out_fall.symbols, ["<bos>", "k", "i", "k", "u", "<eos>"]);

        // "kiku" without fall (pitch 1) DOES devoice "i" before voiceless "k"
        let pitch_flat = [0, 1, 1, 2, 2, 0];
        let out_flat = fe.from_layer1(&syms_fall, &pitch_flat, 4).unwrap().unwrap();
        assert_eq!(out_flat.symbols, ["<bos>", "k", "I", "k", "u", "<eos>"]);

        // Two consecutive candidates where second starts with fricative ("k u sh i t a"):
        // second ("sh i") devoices instead of first ("k u").
        let syms_fric: Vec<String> = ["<bos>", "k", "u", "sh", "i", "t", "a", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let pitch_fric = [0, 1, 1, 2, 2, 2, 2, 0];
        let out_fric = fe.from_layer1(&syms_fric, &pitch_fric, 4).unwrap().unwrap();
        assert_eq!(
            out_fric.symbols,
            ["<bos>", "k", "u", "sh", "I", "t", "a", "<eos>"]
        );
    }

    #[test]
    fn from_layer1_maps_fall_to_high_for_3_level_models_and_validates() {
        let fe = Frontend::new(&test_inventory()).unwrap();
        let syms: Vec<String> = ["<bos>", "a", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let out3 = fe.from_layer1(&syms, &[0, 3, 0], 3).unwrap().unwrap();
        assert_eq!(out3.stress, vec![0, 2, 0]);

        assert!(fe.from_layer1(&syms, &[0, 3], 4).is_err());
        assert!(fe.from_layer1(&syms, &[0, 4, 0], 4).is_err());
        assert!(
            fe.from_layer1(&["a".into(), "<eos>".into()], &[1, 0], 4)
                .is_err()
        );
    }
}
