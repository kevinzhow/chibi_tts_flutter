//! Sings a score: chibi_sing MODEL.gguf SCORE.json OUT.wav
//!
//! SCORE.json: {"voice": "mio", "bpm": 84, "lyrics": "うさぎ おいし", "notes": [[65, 1], [65, 1], ...]}, each note its
//! MIDI number (0 for a rest) and its beats. Optional: "vibrato" (0.85) and "seed" (0). Lyrics: see `singing`.
//! Prints where in OUT.wav, in seconds, the score's first beat is.
use std::fs;

use chibi_core::{gguf, memory::leak_aligned};
use chibi_tts::model::Model;
use chibi_tts_ffi::singing::{Note, sing};
use chibi_tts_ffi::wav::{encode_pcm16_mono_wav, limit_peak};
use serde::Deserialize;

#[derive(Deserialize)]
struct Score {
    voice: String,
    bpm: f32,
    lyrics: String,
    notes: Vec<(i32, f32)>,
    #[serde(default = "gentle")]
    vibrato: f32,
    #[serde(default)]
    seed: u32,
}

fn gentle() -> f32 {
    0.85
}

fn run(model: &str, score: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let score: Score = serde_json::from_slice(&fs::read(score)?)?;
    let file = gguf::read(leak_aligned(&fs::read(model)?))?;
    let model = Model::new(&file)?;
    let voice = model.config.voices.iter().position(|v| *v == score.voice)
        .ok_or_else(|| format!("the model's voices are {}", model.config.voices.join(", ")))?;
    let notes: Vec<Note> = score.notes.iter().map(|&(midi, beats)| Note { midi, beats }).collect();
    let mut sung = sing(&model, voice, &score.lyrics, &notes, score.bpm, score.vibrato, score.seed)?;
    limit_peak(&mut sung.audio)?;
    fs::write(out, encode_pcm16_mono_wav(&sung.audio, model.config.sample_rate as u32)?)?;
    println!("{:.4}", sung.first_beat as f32 / model.config.sample_rate);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, score, out] = &args[..] else {
        eprintln!("usage: chibi_sing MODEL.gguf SCORE.json OUT.wav");
        std::process::exit(2);
    };
    if let Err(error) = run(model, score, out) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
