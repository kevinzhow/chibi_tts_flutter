//! Japanese singing with a `ja-l1-1` voice model, by the method of mili-tts v0.3.7 and with nothing retrained.
//!
//! The line is spoken first, at durations the network knows from speech but told the melody's pitch, and the spoken
//! frames are then laid out on the score. A vowel starts on its beat; the consonants before it sound in the time of the
//! note before. Lyrics are kana, one mora a note:
//!
//! - `ー` holds the vowel before it on to the next note.
//! - `っ` belongs to the note before it. `(しん)` puts several morae on one note.
//! - A space is a word boundary. It has no length: pauses are the score's rests.
//! - Kana are sung as written, so the particles は and へ are written わ and え.
//!
//! Telling the acoustic network the melody, and breath noise that follows the glottal pulses, are from
//! `di404/lvdou-tts` (<https://github.com/di404/lvdou-tts>, MIT License).

use std::f32::consts::PI;

use chibi_tts::model::{Model, Options, RetimeOptions, Retimed};
use chibi_yomi::layer1::moras_of;

const LEAD_FRAMES: usize = 4;
const TRAIL_FRAMES: usize = 8;

/// How fast the line is spoken before it is stretched, and the frames a held phone has there. Told to speak a vowel for
/// as long as it is sung, the network lets the voice die away in it.
const SPOKEN_SPEED: f32 = 0.9;
const SPOKEN_NUCLEUS_FRAMES: (usize, usize) = (14, 20);
/// How far below and above the voice's own middle pitch, in log Hz, the network is told a melody goes.
const TOLD_BELOW: f32 = 0.45;
const TOLD_ABOVE: f32 = 0.4;
/// How much slower than spoken a held vowel dies away. Before a consonant it does so as fast as in speech, or the
/// silence before it cuts the line.
const CLOSING: f32 = 1.7;
const CLOSING_TO_CONSONANT: f32 = 1.0;
/// The pitch mark of every sung mora: high, as in an accent phrase without a fall.
const SUNG_MARK: usize = 2;
/// A rest after a note is sung into until only a breath is left, but by no more than `REST_SUNG_FRAMES`.
const BREATH_FRAMES: usize = 8;
const REST_SUNG_FRAMES: usize = 24;
/// How much of a note and of a rest consonants may take.
const NOTE_CONSONANT_SHARE: f32 = 0.45;
const REST_CONSONANT_SHARE: f32 = 0.75;
/// The silence of っ: this much of its note, up to so many frames.
const GEMINATE_SHARE: f32 = 0.25;
const GEMINATE_FRAMES: usize = 16;
/// Frames on each side over which the pitch moves from note to note, and over which it is kept as the voice dies away.
const GLIDE_FRAMES: usize = 5;
const RELEASE_FRAMES: usize = 8;
const VIBRATO_HZ: f32 = 5.3;
const VIBRATO_SEMITONES: f32 = 0.18;
const VIBRATO_DELAY_FRAMES: usize = 16;
const VIBRATO_RAMP_FRAMES: f32 = 14.0;
/// How much the breath noise follows the glottal pulses.
const GLOTTAL_NOISE: f32 = 0.65;
/// How far each note's level is brought to the line's median.
const LEVEL_SHARE: f32 = 0.6;

/// One note of the score, or a rest where `midi` is 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Note {
    pub midi: i32,
    pub beats: f32,
}

/// The phones of one mora group and the notes it is sung on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Syllable {
    phones: Vec<String>,
    /// The phone that is held: the first mora's vowel, or ん.
    nucleus: usize,
    /// Notes after the first that hold it on.
    held: usize,
    word_start: bool,
}

fn is_vowel(phone: &str) -> bool {
    matches!(phone, "a" | "i" | "u" | "e" | "o")
}

fn katakana(c: char) -> char {
    if ('ぁ'..='ゖ').contains(&c) { char::from_u32(c as u32 + 0x60).unwrap_or(c) } else { c }
}

/// Splits kana lyrics into what each note sings.
fn syllables(lyrics: &str) -> Result<Vec<Syllable>, String> {
    let mut out: Vec<Syllable> = Vec::new();
    let (mut word_start, mut group) = (true, None::<String>);
    let chars: Vec<char> = lyrics.chars().map(katakana).collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        let kana = match (c, &mut group) {
            ('(' | '（', None) => {
                group = Some(String::new());
                continue;
            }
            (')' | '）', Some(_)) => group.take().unwrap_or_default(),
            ('(' | '（' | ')' | '）', _) => return Err("the lyrics have an unmatched parenthesis".into()),
            (c, Some(kana)) => {
                kana.push(c);
                continue;
            }
            (c, None) if c.is_whitespace() || matches!(c, '、' | '。' | ',' | '.') => {
                word_start = true;
                continue;
            }
            ('ー', None) => {
                out.last_mut().ok_or("ー has no mora before it")?.held += 1;
                continue;
            }
            ('ッ', None) => {
                out.last_mut().ok_or("っ has no mora before it")?.phones.push("cl".into());
                continue;
            }
            (c, None) => {
                let mut kana = String::from(c);
                while let Some(&small) = chars.get(i).filter(|c| "ァィゥェォャュョヮ".contains(**c)) {
                    kana.push(small);
                    i += 1;
                }
                kana
            }
        };
        let mut phones: Vec<String> = moras_of(&kana)?.concat();
        let nucleus = phones.iter().position(|p| is_vowel(p)).or_else(|| phones.iter().position(|p| p == "N"));
        let nucleus = nucleus.ok_or_else(|| format!("{kana} cannot be sung on a note"))?;
        // In speech i and u are whispered between voiceless consonants, as in ひかり, and a note would be lost. A long
        // vowel never is, so the network is given one; its second half ends the note.
        if matches!(phones[nucleus].as_str(), "i" | "u") {
            phones.insert(nucleus, phones[nucleus].clone());
        }
        out.push(Syllable { phones, nucleus, held: 0, word_start });
        word_start = false;
    }
    if group.is_some() {
        return Err("the lyrics have an unmatched parenthesis".into());
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Edge,
    Boundary,
    Rest,
    Consonant,
    Nucleus,
}

struct Token {
    symbol: String,
    role: Role,
}

/// A stretch of the score with one thing in it: a syllable on its notes, or a rest.
struct Span {
    /// Its tokens, and the one that is held.
    tokens: std::ops::Range<usize>,
    nucleus: Option<usize>,
    /// `(midi, frames)` of its notes.
    notes: Vec<(f32, usize)>,
}

impl Span {
    fn frames(&self) -> usize {
        self.notes.iter().map(|n| n.1).sum()
    }
}

/// The frames of each note, rounded so that the error does not add up over the song.
fn note_frames(notes: &[Note], bpm: f32, frames_per_second: f32) -> Vec<usize> {
    let (mut beats, mut done) = (0f64, 0usize);
    notes.iter().map(|n| {
        beats += f64::from(n.beats);
        let end = (beats * 60.0 / f64::from(bpm) * f64::from(frames_per_second)).round() as usize;
        let frames = end - done;
        done = end;
        frames
    }).collect()
}

fn plan(notes: &[Note], frames: &[usize], syllables: &[Syllable]) -> Result<(Vec<Token>, Vec<Span>), String> {
    let token = |symbol: &str, role| Token { symbol: symbol.into(), role };
    let mut tokens = vec![token("<bos>", Role::Edge)];
    let mut spans: Vec<Span> = Vec::new();
    let (mut next, mut held) = (0, 0);
    for (note, &frames) in notes.iter().zip(frames) {
        let midi = note.midi as f32;
        if note.midi <= 0 {
            tokens.push(token("_", Role::Rest));
            spans.push(Span { tokens: tokens.len() - 1..tokens.len(), nucleus: None, notes: vec![(0.0, frames)] });
            continue;
        }
        if held > 0 {
            let span = spans.last_mut().filter(|s| s.nucleus.is_some()).ok_or("ー cannot hold a mora over a rest")?;
            span.notes.push((midi, frames));
            held -= 1;
            continue;
        }
        let syllable = &syllables[next];
        next += 1;
        held = syllable.held;
        if syllable.word_start && spans.last().is_some_and(|s| s.nucleus.is_some()) {
            tokens.push(token("<sp>", Role::Boundary));
        }
        let start = tokens.len();
        tokens.extend(syllable.phones.iter().enumerate()
            .map(|(i, p)| token(p, if i == syllable.nucleus { Role::Nucleus } else { Role::Consonant })));
        spans.push(Span { tokens: start..tokens.len(), nucleus: Some(start + syllable.nucleus), notes: vec![(midi, frames)] });
    }
    tokens.push(token("<eos>", Role::Edge));
    Ok((tokens, spans))
}

/// Most frames of a sung consonant.
fn most_frames(phone: &str) -> usize {
    match phone {
        "b" | "d" | "g" | "r" | "by" | "gy" | "ry" | "dy" | "gw" => 5,
        "k" | "t" | "p" | "ky" | "py" | "ty" | "kw" => 7,
        "cl" => GEMINATE_FRAMES,
        "N" | "a" | "i" | "u" | "e" | "o" => 14,
        _ => 9,
    }
}

fn spoken_frames(tokens: &[Token], predicted: &[usize]) -> Vec<usize> {
    let last = tokens.len() - 1;
    tokens.iter().zip(predicted).enumerate().map(|(i, (token, &d))| match token.role {
        Role::Edge if i == last => TRAIL_FRAMES,
        Role::Edge => LEAD_FRAMES,
        Role::Boundary => 0,
        Role::Rest => d.clamp(8, 20),
        Role::Nucleus => d.clamp(SPOKEN_NUCLEUS_FRAMES.0, SPOKEN_NUCLEUS_FRAMES.1),
        Role::Consonant => d.clamp(2, 14),
    }).collect()
}

/// The frames each token sounds for in the song.
fn sung_frames(tokens: &[Token], spans: &[Span], spoken: &[usize]) -> Vec<usize> {
    let mut time: Vec<usize> = spans.iter().map(Span::frames).collect();
    for i in 1..spans.len() {
        if spans[i].nucleus.is_none() && spans[i - 1].nucleus.is_some() {
            let sung = time[i].saturating_sub(BREATH_FRAMES).min(REST_SUNG_FRAMES);
            time[i - 1] += sung;
            time[i] -= sung;
        }
    }
    // The consonants before the first vowel come before the first beat.
    let mut out: Vec<usize> = tokens.iter().zip(spoken)
        .map(|(t, &d)| if t.role == Role::Consonant { d.min(most_frames(&t.symbol)) } else { d }).collect();
    // The silence of っ grows with its note, or a listener takes it for the next consonant's own.
    for span in spans {
        for t in span.tokens.clone().filter(|&t| tokens[t].symbol == "cl") {
            out[t] = out[t].max((span.frames() as f32 * GEMINATE_SHARE) as usize).min(GEMINATE_FRAMES);
        }
    }
    for (i, span) in spans.iter().enumerate() {
        let onset = |s: &Span| s.nucleus.map_or(0..0, |n| s.tokens.start..n);
        let coda = span.nucleus.map_or(0..0, |n| n + 1..span.tokens.end);
        let next = spans.get(i + 1).map_or(0..0, onset);
        let mut shrink = |part: Vec<usize>, room: usize| {
            let total: usize = part.iter().map(|&t| out[t]).sum();
            if total > room {
                part.iter().for_each(|&t| out[t] = (out[t] * room / total).max(1));
            }
        };
        let consonants: Vec<usize> = coda.chain(next).collect();
        shrink(consonants.clone(), (time[i] as f32 * if span.nucleus.is_some() { NOTE_CONSONANT_SHARE } else { REST_CONSONANT_SHARE }) as usize);
        while consonants.iter().map(|&t| out[t]).sum::<usize>() >= time[i].max(1) {
            let Some(&longest) = consonants.iter().max_by_key(|&&t| out[t]).filter(|&&t| out[t] > 0) else { break };
            out[longest] -= 1;
        }
        out[span.nucleus.unwrap_or(span.tokens.start)] = time[i] - consonants.iter().map(|&t| out[t]).sum::<usize>();
    }
    out
}

/// Where among a vowel's spoken frames each of its `sung` frames is taken from: it opens and closes as it was spoken
/// and stays, wandering a little, where it is fullest.
fn stretched(energy: &[f32], sung: usize, closing: f32, mut random: impl FnMut() -> f32) -> Vec<f32> {
    let spoken = energy.len();
    if sung <= spoken {
        return (0..sung).map(|k| ((k as f32 + 0.5) / sung as f32 * spoken as f32 - 0.5).max(0.0)).collect();
    }
    let around = |i: usize| energy[i.max(1) - 1] + energy[i] + energy[(i + 1).min(spoken - 1)];
    let (from, to) = ((spoken as f32 * 0.4) as usize, ((spoken as f32 * 0.6) as usize).max(1));
    let fullest = (from..=to).max_by(|&a, &b| around(a).total_cmp(&around(b))).unwrap_or(from) as f32;
    let opening = (fullest + 1.0) * 1.3;
    let closing = ((spoken as f32 - fullest) * closing).min(sung as f32 * 0.4);
    let (mut slow, mut slower) = (0f32, 0f32);
    (0..sung).map(|k| {
        let since = k as f32 + 0.5;
        let left = sung as f32 - since;
        let mut place = fullest;
        if since < opening {
            let rest = 1.0 - since / opening;
            place = (fullest + 0.5) * (1.0 - rest * rest) - 0.5;
        }
        if left < closing {
            place += (spoken as f32 - 0.5 - fullest) * (1.0 - left / closing).powf(1.5);
        }
        slow += 0.22 * (random() - slow);
        slower += 0.22 * (slow - slower);
        let held = ((since - opening) / 6.0).clamp(0.0, 1.0) * ((left - closing) / 6.0).clamp(0.0, 1.0);
        (place + held * 2.0 * slower).clamp(0.0, spoken as f32 - 1.0)
    }).collect()
}

fn hz(midi: f32) -> f32 {
    440.0 * 2f32.powf((midi - 69.0) / 12.0)
}

/// The pitch of each sung frame in Hz, 0 in rests after the voice has died away.
fn melody(spans: &[Span], sung: &[usize], vibrato: f32, seed: u32, frame_seconds: f32) -> Vec<f32> {
    let starts: Vec<usize> = std::iter::once(0).chain(sung.iter().scan(0, |at, &d| { *at += d; Some(*at) })).collect();
    let mut midi = vec![f32::NAN; starts[sung.len()]];
    let mut shake = vec![0f32; midi.len()];
    let seed = (seed.wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0;
    let (rate, phase) = (VIBRATO_HZ + (seed - 0.5) * 0.55, seed * 2.0 * PI);
    let mut before = None::<f32>;
    for span in spans {
        let Some(nucleus) = span.nucleus else { before = None; continue };
        let (mut from, end) = (starts[span.tokens.start], starts[span.tokens.end]);
        // The notes after the first begin on their own beats, counted from the vowel's.
        let mut beat = starts[nucleus];
        for (i, &(pitch, frames)) in span.notes.iter().enumerate() {
            beat += frames;
            let to = if i + 1 == span.notes.len() { end } else { beat.min(end) };
            midi[from..to].fill(pitch);
            // A note after silence is reached from a little below, and one repeated is struck again.
            let scoop = match before { None => 0.22, Some(p) if p == pitch => 0.15, _ => 0.0 };
            midi[from..to.min(from + 2)].iter_mut().for_each(|m| *m -= scoop);
            let sound = if i == 0 { starts[nucleus] } else { from };
            let settled = (sound + VIBRATO_DELAY_FRAMES).min(to);
            for (t, shake) in shake.iter_mut().enumerate().take(to).skip(settled) {
                let since = (t - sound - VIBRATO_DELAY_FRAMES) as f32;
                let fade = ((since + 0.5) / VIBRATO_RAMP_FRAMES).min(1.0).min((to - t) as f32 / 4.0);
                *shake = VIBRATO_SEMITONES * vibrato * (0.5 - 0.5 * (PI * fade.min(1.0)).cos())
                    * (2.0 * PI * rate * since * frame_seconds + phase).sin();
            }
            before = Some(pitch);
            from = to;
        }
    }
    let half = GLIDE_FRAMES as isize;
    let mut out: Vec<f32> = (0..midi.len()).map(|t| {
        if midi[t].is_nan() { return 0.0 }
        let (mut sum, mut weight) = (0.0, 0.0);
        for side in [-1isize, 1] {
            for i in 0..=half {
                let Some(&m) = usize::try_from(t as isize + side * i).ok().and_then(|at| midi.get(at)).filter(|m| !m.is_nan()) else { break };
                let w = (0.5 + 0.5 * (PI * i as f32 / (half + 1) as f32).cos()) * if i == 0 { 0.5 } else { 1.0 };
                sum += w * m;
                weight += w;
            }
        }
        hz(sum / weight + shake[t])
    }).collect();
    for span in spans.iter().filter(|s| s.nucleus.is_none()) {
        let (from, to) = (starts[span.tokens.start], starts[span.tokens.end]);
        if from > 0 && out[from - 1] > 0.0 {
            let held = out[from - 1];
            out[from..to.min(from + RELEASE_FRAMES)].fill(held);
        }
    }
    out
}

/// Brings each note part of the way to the line's median level.
fn even_out(audio: &mut [f32], sung: &[usize], spans: &[Span], hop: usize) {
    let starts: Vec<usize> = std::iter::once(0).chain(sung.iter().scan(0, |at, &d| { *at += d; Some(*at) })).collect();
    let frames = starts[sung.len()];
    let level: Vec<f32> = audio.chunks_exact(hop).map(|f| 10.0 * (f.iter().map(|v| v * v).sum::<f32>() / hop as f32 + 1e-12).log10()).collect();
    let rank = |mut v: Vec<f32>, q: f32| { v.sort_by(f32::total_cmp); v[((v.len() - 1) as f32 * q) as usize] };
    let notes: Vec<(usize, usize, f32)> = spans.iter().filter_map(|s| {
        let n = s.nucleus?;
        Some((starts[s.tokens.start], starts[s.tokens.end], rank(level[starts[n]..starts[n + 1]].to_vec(), 0.75)))
    }).collect();
    let goal = rank(notes.iter().map(|n| n.2).collect(), 0.5);
    let mut gain = vec![f32::NAN; frames];
    for &(a, b, l) in &notes {
        gain[a..b].fill((LEVEL_SHARE * (goal - l)).clamp(-5.0, 7.0));
    }
    let mut last = LEVEL_SHARE * (goal - notes[0].2);
    for g in &mut gain {
        if g.is_nan() { *g = last }
        last = *g;
    }
    let smooth: Vec<f32> = (0..frames).map(|t| {
        let near = &gain[t.saturating_sub(7)..(t + 8).min(frames)];
        near.iter().sum::<f32>() / near.len() as f32
    }).collect();
    for (i, v) in audio.iter_mut().enumerate() {
        let x = (i as f32 / hop as f32 - 0.5).max(0.0);
        let t = (x as usize).min(frames - 1);
        let u = (x - t as f32).min(1.0);
        *v *= 10f32.powf((smooth[t] * (1.0 - u) + smooth[(t + 1).min(frames - 1)] * u) / 20.0);
    }
}

/// A sung line.
pub struct Sung {
    pub audio: Vec<f32>,
    /// The sample of the score's time 0. What is before it is the first note's consonant.
    pub first_beat: usize,
    /// Hz, one value a frame.
    pub f0: Vec<f32>,
}

/// Sings kana `lyrics` on `notes` at `bpm` beats a minute. At `vibrato` 1 a held note moves 18 cents up and down.
pub fn sing(model: &Model<'_>, voice: usize, lyrics: &str, notes: &[Note], bpm: f32, vibrato: f32, seed: u32) -> Result<Sung, String> {
    if model.config.input_layout != "ja-l1-1" {
        return Err("only a ja-l1-1 model sings kana".into());
    }
    if !(20.0..=300.0).contains(&bpm) || !(0.0..=3.0).contains(&vibrato) {
        return Err("bpm must be between 20 and 300 and vibrato between 0 and 3".into());
    }
    if notes.iter().any(|n| !(0.05..=64.0).contains(&n.beats) || n.midi > 96) {
        return Err("a note must last 0.05 to 64 beats and be no higher than MIDI 96".into());
    }
    let c = &model.config;
    let syllables = syllables(lyrics)?;
    let wanted: usize = syllables.iter().map(|s| 1 + s.held).sum();
    let sung_notes = notes.iter().filter(|n| n.midi > 0).count();
    if wanted != sung_notes || wanted == 0 {
        return Err(format!("the lyrics fill {wanted} notes and the score has {sung_notes}"));
    }
    let frames = note_frames(notes, bpm, c.sample_rate / c.hop as f32);
    if frames.iter().any(|&f| f < 3) {
        return Err("a note is too short to sing".into());
    }
    let (tokens, spans) = plan(notes, &frames, &syllables)?;
    let ids = tokens.iter().map(|t| c.symbols.iter().position(|s| *s == t.symbol).ok_or_else(|| format!("the model has no {}", t.symbol)))
        .collect::<Result<Vec<_>, _>>()?;
    let stress: Vec<usize> = tokens.iter().map(|t| if matches!(t.role, Role::Consonant | Role::Nucleus) { SUNG_MARK } else { 0 }).collect();
    let options = Options { voice, speed: SPOKEN_SPEED, pitch_shift: 0.0, pitch_range: 1.0, seed };
    let mut out = model.synthesize_retimed_with_options::<String>(
        &ids, &stress, &options, None,
        |predicted| Ok(spoken_frames(&tokens, &predicted)),
        Some(|spoken: &[usize], lf0: &[f32]| {
            let mut out = lf0.to_vec();
            let starts: Vec<usize> = std::iter::once(0).chain(spoken.iter().scan(0, |at, &d| { *at += d; Some(*at) })).collect();
            // Each voice is told only pitches near those it speaks at.
            let mut said: Vec<f32> = spans.iter().filter_map(|s| s.nucleus).flat_map(|n| lf0[starts[n]..starts[n + 1]].iter().copied()).collect();
            said.sort_by(f32::total_cmp);
            let middle = said[said.len() / 2];
            for span in spans.iter().filter(|s| s.nucleus.is_some()) {
                let midi = span.notes.iter().map(|n| n.0 * n.1 as f32).sum::<f32>() / span.frames() as f32;
                let told = (hz(midi) / c.pitch_reference).ln().clamp(middle - TOLD_BELOW, middle + TOLD_ABOVE);
                out[starts[span.tokens.start]..starts[span.tokens.end]].fill(told);
            }
            Ok(out)
        }),
        |spoken, energy| {
            let durations = sung_frames(&tokens, &spans, spoken);
            let mut state = seed.wrapping_mul(747_796_405) | 1;
            let mut random = || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as f32 / 2_147_483_648.0 - 1.0
            };
            let (mut source, mut at) = (Vec::new(), 0usize);
            for (i, (token, (&said, &sung))) in tokens.iter().zip(spoken.iter().zip(&durations)).enumerate() {
                // The consonant after <sp>, which has no frames, is the next one.
                let next = tokens[i + 1..].iter().find(|t| t.role != Role::Boundary).map(|t| t.role);
                let closing = if next == Some(Role::Consonant) { CLOSING_TO_CONSONANT } else { CLOSING };
                let places = if token.role == Role::Nucleus {
                    stretched(&energy[at..at + said], sung, closing, &mut random)
                } else {
                    (0..sung).map(|k| (k as f32 + 0.5) / sung as f32 * said as f32 - 0.5).collect()
                };
                source.extend(places.iter().map(|p| (at as f32 + p).max(0.0)));
                at += said;
            }
            let f0 = melody(&spans, &durations, vibrato, seed, c.hop as f32 / c.sample_rate);
            Ok(Retimed { source, f0, durations })
        },
        RetimeOptions { glottal_noise_mod: GLOTTAL_NOISE, glottal_phase_offset: 0.0 },
    )?;
    even_out(&mut out.audio, &out.durations, &spans, c.hop);
    // A leading rest keeps its time; a leading syllable puts its consonants before the beat.
    let first = spans[0].nucleus.unwrap_or(spans[0].tokens.start);
    let first_beat = out.durations[..first].iter().sum::<usize>() * c.hop;
    Ok(Sung { audio: out.audio, first_beat, f0: out.f0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phones(s: &Syllable) -> String {
        s.phones.join(" ")
    }

    #[test]
    fn kana_become_one_syllable_a_note() {
        let got = syllables("きって ちょーと (しん)").unwrap();
        assert_eq!(got.iter().map(phones).collect::<Vec<_>>(), ["k i i cl", "t e", "ch o", "t o", "sh i i N"]);
        assert_eq!(got.iter().map(|s| s.held).collect::<Vec<_>>(), [0, 0, 1, 0, 0]);
        assert_eq!(got.iter().map(|s| s.word_start).collect::<Vec<_>>(), [true, false, true, false, true]);
        assert_eq!(got.iter().map(|s| s.nucleus).collect::<Vec<_>>(), [1, 1, 1, 1, 1]);
        assert_eq!(syllables("ほん").unwrap()[1].nucleus, 0);
        for wrong in ["ーあ", "っか", "(あ", "あ)", "海", "(っ)"] {
            assert!(syllables(wrong).is_err(), "{wrong}");
        }
    }

    fn line(lyrics: &str, notes: &[(i32, f32)]) -> Result<(Vec<Token>, Vec<Span>, Vec<usize>), String> {
        let notes: Vec<Note> = notes.iter().map(|&(midi, beats)| Note { midi, beats }).collect();
        let frames = note_frames(&notes, 90.0, 93.75);
        let (tokens, spans) = plan(&notes, &frames, &syllables(lyrics)?)?;
        let sung = sung_frames(&tokens, &spans, &spoken_frames(&tokens, &vec![9; tokens.len()]));
        Ok((tokens, spans, sung))
    }

    #[test]
    fn every_vowel_starts_on_its_beat() {
        let (_, spans, sung) = line("さくーら まって", &[(69, 1.0), (69, 1.0), (71, 0.5), (67, 1.5), (0, 1.0), (60, 1.0), (62, 2.0)]).unwrap();
        let first = spans[0].nucleus.unwrap();
        let at = |token: usize| sung[first..token].iter().sum::<usize>();
        // A beat is 62.5 frames. く is held over two notes and ら follows them.
        let beats = [(1, 1.0), (2, 2.5), (4, 5.0), (5, 6.0)];
        for (span, beat) in beats {
            assert!((at(spans[span].nucleus.unwrap()) as f32 - beat * 62.5).abs() <= 1.0, "note {span}");
        }
    }

    #[test]
    fn a_held_mora_changes_pitch_on_the_beat() {
        let (_, spans, sung) = line("あー", &[(60, 2.0), (67, 2.0)]).unwrap();
        let f0 = melody(&spans, &sung, 0.0, 1, 256.0 / 24000.0);
        let beat = LEAD_FRAMES + 125;
        assert!((f0[beat - 20] - hz(60.0)).abs() < 0.1 && (f0[beat + 20] - hz(67.0)).abs() < 0.1);
        assert!(f0[beat - 1] < hz(63.9) && f0[beat] > hz(63.1));
    }

    #[test]
    fn a_hold_over_a_rest_is_refused() {
        assert!(line("あーか", &[(60, 1.0), (0, 1.0), (60, 1.0), (60, 1.0)]).is_err());
    }
}
