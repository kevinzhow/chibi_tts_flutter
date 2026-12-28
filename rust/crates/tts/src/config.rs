//! The constants of the file's keys, and the classes of the input symbols that synthesis treats apart.
use chibi_core::gguf::Gguf;

use crate::layout::{LAYOUT_JA_L1_1, LAYOUT_ZH_L1_1, key};

pub struct Config {
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    pub kernel: usize,
    pub encoder_layers: usize,
    pub prosody_layers: usize,
    pub acoustic_layers: usize,
    pub predictor: usize,
    pub hop: usize,
    pub sample_rate: f32,
    pub synth_fft: usize,
    pub synth_hop: usize,
    pub noise_fft: usize,
    pub noise_hop: usize,
    pub cep_causal: usize,
    pub cep_anti: usize,
    pub noise_cep: usize,
    pub harmonic_limit: f32,
    pub f0_min: f32,
    pub f0_max: f32,
    pub pitch_reference: f32,
    pub max_tokens: usize,
    pub max_frames: usize,
    /// Input layout identifier (e.g. "ja-l1-1", "zh-l1-1").
    pub input_layout: String,
    /// Devoicing rule identifier (e.g. "devoice-v2", "none").
    pub input_devoice: String,
    /// The input symbols in id order.
    pub symbols: Vec<String>,
    /// Values of the pitch mark: e.g. 4 for ja-l1-1 or 6 for zh-l1-1.
    pub pitch_values: usize,
    pub voices: Vec<String>,
    /// Radians of phase noise in the harmonic filter, one value a voice.
    pub phase_noise: Vec<f32>,
    pub phase_smooth: usize,
    pub phase_start: f32,
    pub phase_full: f32,
    /// By id: the phonemes and <unk>, which always get frames; the voiced vowels; the utterance's edges.
    pub phones: Vec<bool>,
    pub vowels: Vec<bool>,
    pub edges: Vec<bool>,
}

// chibi_tts.text: the symbols of layout ja-l1-1 that are not phonemes, and the vowels.
const JA_NOT_PHONES: [&str; 7] = ["<pad>", "<bos>", "<eos>", "<sp>", "_", "?", "!"];
const JA_VOWELS: [&str; 5] = ["a", "i", "u", "e", "o"];
const ZH_NOT_PHONES: [&str; 12] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "#1", "#2", ",", ".", "?", "!", "—", "…",
];
const ZH_VOWELS: [&str; 38] = [
    "a", "o", "e", "i", "u", "ü",
    "ai", "ei", "ao", "ou",
    "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui",
    "üe",
    "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong",
    "uan", "un", "uang", "ueng",
    "üan", "ün",
    "er", "ir", "iz",
];
const EDGES: [&str; 2] = ["<bos>", "<eos>"];

impl Config {
    pub fn read(g: &Gguf) -> Result<Self, String> {
        let int = |name: &str| g.usize(&key(name));
        let float = |name: &str| g.f32(&key(name));
        let input_layout = g.str(&key("input.layout"))?.to_owned();
        let input_devoice = g.str(&key("input.devoice"))?.to_owned();
        let symbols = g.strings(&key("input.symbols"))?;
        let voices = g.strings(&key("voices"))?;
        let phase_noise = g.f32s(&key("phase_noise"))?;
        if phase_noise.len() != voices.len() {
            return Err(format!("{} has {} values for {} voices", key("phase_noise"), phase_noise.len(), voices.len()));
        }
        let not_phones_override = if g.keys.contains_key(&key("input.not_phones")) {
            Some(g.strings(&key("input.not_phones"))?)
        } else {
            None
        };
        let vowels_override = if g.keys.contains_key(&key("input.vowels")) {
            Some(g.strings(&key("input.vowels"))?)
        } else {
            None
        };
        let (default_not_phones, default_vowels): (&[&str], &[&str]) = match input_layout.as_str() {
            LAYOUT_JA_L1_1 => (&JA_NOT_PHONES, &JA_VOWELS),
            LAYOUT_ZH_L1_1 => (&ZH_NOT_PHONES, &ZH_VOWELS),
            other => {
                return Err(format!(
                    "{} is {other}; this runtime reads {LAYOUT_JA_L1_1} or {LAYOUT_ZH_L1_1}",
                    key("input.layout")
                ));
            }
        };
        let is_not_phone = |s: &str| match &not_phones_override {
            Some(list) => list.iter().any(|x| x == s),
            None => default_not_phones.contains(&s),
        };
        let is_vowel = |s: &str| match &vowels_override {
            Some(list) => list.iter().any(|x| x == s),
            None => default_vowels.contains(&s),
        };
        let phones: Vec<bool> = symbols.iter().map(|s| !is_not_phone(s)).collect();
        let vowels: Vec<bool> = symbols.iter().map(|s| is_vowel(s)).collect();
        let edges: Vec<bool> = symbols.iter().map(|s| EDGES.contains(&s.as_str())).collect();
        let count = |flags: &[bool]| flags.iter().filter(|f| **f).count();
        let expected_vowels = match &vowels_override {
            Some(list) => list.len(),
            None => default_vowels.len(),
        };
        if count(&vowels) != expected_vowels || count(&edges) != EDGES.len() {
            return Err(format!("{} lacks a vowel or an edge symbol", key("input.symbols")));
        }
        Ok(Config {
            channels: int("channels")?, heads: int("heads")?, feedforward: int("feedforward")?, kernel: int("kernel")?,
            encoder_layers: int("encoder_layers")?, prosody_layers: int("prosody_layers")?, acoustic_layers: int("acoustic_layers")?,
            predictor: int("predictor_channels")?, hop: int("hop")?, sample_rate: int("sample_rate")? as f32,
            synth_fft: int("synth_fft")?, synth_hop: int("synth_hop")?, noise_fft: int("noise_fft")?, noise_hop: int("noise_hop")?,
            cep_causal: int("cep_causal")?, cep_anti: int("cep_anti")?, noise_cep: int("noise_cep")?,
            harmonic_limit: float("harmonic_limit")?, f0_min: float("f0_min")?, f0_max: float("f0_max")?,
            pitch_reference: float("pitch_reference_hz")?, max_tokens: int("max_tokens")?, max_frames: int("max_frames")?,
            input_layout, input_devoice,
            pitch_values: int("input.pitch_values")?, phase_smooth: int("phase_noise_smooth")?,
            phase_start: float("phase_noise_start")?, phase_full: float("phase_noise_full")?,
            symbols, voices, phase_noise, phones, vowels, edges,
        })
    }
}
