use std::alloc::{Layout, alloc, dealloc};
use std::fs;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::ptr::NonNull;

use chibi_tts::model::{Model as TtsModel, Options as TtsOptions};
use chibi_yomi::model::Model as YomiModel;
use chibi_yomi::words::Words;
use unicode_normalization::UnicodeNormalization;

use crate::frontend::{Frontend, ModelInput, finished, sentences, shorter};
use crate::wav::{encode_pcm16_mono_wav, limit_peak};

struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

impl AlignedBytes {
    const ALIGN: usize = 32;

    fn from_file(path: &Path) -> Result<Self, EngineError> {
        let data = fs::read(path)
            .map_err(|e| EngineError::io(format!("failed to read {}: {e}", path.display())))?;
        Self::from_slice(&data)
    }

    fn from_slice(data: &[u8]) -> Result<Self, EngineError> {
        let alloc_size = data.len().max(1);
        let layout = Layout::from_size_align(alloc_size, Self::ALIGN)
            .map_err(|e| EngineError::io(format!("invalid allocation layout: {e}")))?;
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| EngineError::io(format!("out of memory allocating {alloc_size} bytes")))?;
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr(), data.len());
            }
        }
        Ok(Self {
            ptr,
            len: data.len(),
            layout,
        })
    }

    unsafe fn as_static_slice(&self) -> &'static [u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ErrorCode {
    InvalidArgument = 1,
    IoOrModelLoad = 2,
    Synthesis = 3,
    InternalPanic = 4,
}

#[derive(Clone, Debug)]
pub struct EngineError {
    pub code: ErrorCode,
    pub message: String,
}

impl EngineError {
    pub fn invalid_arg(message: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::InvalidArgument,
            message: message.into(),
        }
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::IoOrModelLoad,
            message: message.into(),
        }
    }

    pub fn synthesis(message: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::Synthesis,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

#[derive(Clone, Copy, Debug)]
pub struct SynthesisParams<'a> {
    pub voice: Option<&'a str>,
    pub speed: f32,
    pub pitch_shift: f32,
    pub seed: u32,
}

impl Default for SynthesisParams<'_> {
    fn default() -> Self {
        Self {
            voice: None,
            speed: 1.0,
            pitch_shift: 0.0,
            seed: 0,
        }
    }
}

pub struct ChibiEngine {
    tts: ManuallyDrop<TtsModel<'static>>,
    yomi: ManuallyDrop<YomiModel<'static>>,
    words: Words,
    frontend: Frontend,
    tts_bytes: ManuallyDrop<AlignedBytes>,
    yomi_bytes: ManuallyDrop<AlignedBytes>,
}

impl Drop for ChibiEngine {
    fn drop(&mut self) {
        unsafe {
            ManuallyDrop::drop(&mut self.tts);
            ManuallyDrop::drop(&mut self.yomi);
            ManuallyDrop::drop(&mut self.tts_bytes);
            ManuallyDrop::drop(&mut self.yomi_bytes);
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ChibiEngine>();
};

impl ChibiEngine {
    pub fn from_paths(
        tts_gguf_path: &Path,
        yomi_gguf_path: &Path,
        words_tsv_path: Option<&Path>,
    ) -> Result<Self, EngineError> {
        let tts_bytes = AlignedBytes::from_file(tts_gguf_path)?;
        let yomi_bytes = AlignedBytes::from_file(yomi_gguf_path)?;

        let tts_slice = unsafe { tts_bytes.as_static_slice() };
        let tts_gguf = chibi_core::gguf::read(tts_slice)
            .map_err(|e| EngineError::io(format!("invalid TTS GGUF {}: {e}", tts_gguf_path.display())))?;
        let tts = TtsModel::new(&tts_gguf)
            .map_err(|e| EngineError::io(format!("failed to load TTS model: {e}")))?;

        let yomi_slice = unsafe { yomi_bytes.as_static_slice() };
        let yomi_gguf = chibi_core::gguf::read(yomi_slice)
            .map_err(|e| EngineError::io(format!("invalid yomi GGUF {}: {e}", yomi_gguf_path.display())))?;
        let yomi = YomiModel::new(&yomi_gguf)
            .map_err(|e| EngineError::io(format!("failed to load yomi model: {e}")))?;

        let words = match words_tsv_path {
            Some(path) => {
                let raw = fs::read_to_string(path).map_err(|e| {
                    EngineError::io(format!("failed to read dictionary {}: {e}", path.display()))
                })?;
                let normalized: String = raw.nfkc().collect();
                Words::parse(&normalized).map_err(|e| {
                    EngineError::io(format!("invalid dictionary {}: {e}", path.display()))
                })?
            }
            None => Words::default(),
        };

        let frontend = Frontend::new(&tts.config.symbols).map_err(EngineError::io)?;

        Ok(Self {
            tts: ManuallyDrop::new(tts),
            yomi: ManuallyDrop::new(yomi),
            words,
            frontend,
            tts_bytes: ManuallyDrop::new(tts_bytes),
            yomi_bytes: ManuallyDrop::new(yomi_bytes),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.tts.config.sample_rate.round() as u32
    }

    pub fn voices(&self) -> &[String] {
        &self.tts.config.voices
    }

    pub fn voices_csv(&self) -> String {
        self.tts.config.voices.join(",")
    }

    pub fn synthesize_wav(
        &self,
        text: &str,
        params: SynthesisParams<'_>,
    ) -> Result<Vec<u8>, EngineError> {
        let options = self.resolve_options(params)?;
        let mut utterances = Vec::new();
        for sentence in sentences(&finished(text)) {
            self.collect_utterances(&sentence, &mut utterances)?;
        }
        if utterances.is_empty() {
            return Err(EngineError::synthesis(
                "chibi-tts reads Japanese sentences only.",
            ));
        }

        let mut audio = Vec::new();
        for utt in &utterances {
            let out = self
                .tts
                .synthesize::<String>(&utt.ids, &utt.stress, &options, None, None, Ok)
                .map_err(EngineError::synthesis)?;
            audio.extend_from_slice(&out.audio);
        }

        limit_peak(&mut audio).map_err(EngineError::synthesis)?;
        encode_pcm16_mono_wav(&audio, self.sample_rate()).map_err(EngineError::synthesis)
    }

    pub fn synthesize_layer1_wav(
        &self,
        symbols: &[String],
        pitch: &[u8],
        params: SynthesisParams<'_>,
    ) -> Result<Vec<u8>, EngineError> {
        let options = self.resolve_options(params)?;
        let input = self
            .frontend
            .from_layer1(symbols, pitch, self.tts.config.pitch_values)
            .map_err(EngineError::invalid_arg)?
            .ok_or_else(|| EngineError::synthesis("layer 1 has nothing to pronounce"))?;

        if input.ids.len() > self.tts.config.max_tokens {
            return Err(EngineError::invalid_arg(format!(
                "layer 1 has {} tokens, exceeding max_tokens {}",
                input.ids.len(),
                self.tts.config.max_tokens
            )));
        }

        let mut out = self
            .tts
            .synthesize::<String>(&input.ids, &input.stress, &options, None, None, Ok)
            .map_err(EngineError::synthesis)?;
        limit_peak(&mut out.audio).map_err(EngineError::synthesis)?;
        encode_pcm16_mono_wav(&out.audio, self.sample_rate()).map_err(EngineError::synthesis)
    }

    fn resolve_options(&self, params: SynthesisParams<'_>) -> Result<TtsOptions, EngineError> {
        if !(0.25..=4.0).contains(&params.speed) || !params.speed.is_finite() {
            return Err(EngineError::invalid_arg(format!(
                "speed {} must be finite and between 0.25 and 4.0",
                params.speed
            )));
        }
        if !params.pitch_shift.is_finite() {
            return Err(EngineError::invalid_arg("pitch_shift must be finite"));
        }

        let voice = match params.voice.map(str::trim).filter(|v| !v.is_empty()) {
            None => 0,
            Some(name) => self
                .tts
                .config
                .voices
                .iter()
                .position(|v| v == name)
                .ok_or_else(|| {
                    EngineError::invalid_arg(format!(
                        "no voice '{name}'; available voices: {}",
                        self.voices_csv()
                    ))
                })?,
        };

        Ok(TtsOptions {
            voice,
            speed: params.speed,
            pitch_shift: params.pitch_shift,
            pitch_range: 1.0,
            seed: params.seed,
        })
    }

    fn collect_utterances(
        &self,
        sentence: &str,
        out: &mut Vec<ModelInput>,
    ) -> Result<(), EngineError> {
        let normalized: String = sentence.nfkc().collect();
        let trimmed = normalized.trim();
        if trimmed.is_empty() {
            return Ok(());
        }

        let (text, spans) = self.words.find(trimmed, &Words::default());
        let reading = match self.yomi.read(&text, &spans) {
            Ok(reading) => reading,
            Err(_) => return self.split_and_collect(sentence, out),
        };

        let layer = match chibi_yomi::layer1::layer1(&text, &reading.tokens, &reading.long) {
            Ok(layer) => layer,
            Err(_) => return Ok(()),
        };

        let Some(input) = self
            .frontend
            .from_layer1(&layer.symbols, &layer.pitch, self.tts.config.pitch_values)
            .map_err(EngineError::synthesis)?
        else {
            return Ok(());
        };

        let token_limit = self.tts.config.max_tokens.saturating_sub(12);
        if input.ids.len() <= token_limit {
            out.push(input);
            return Ok(());
        }

        self.split_and_collect(sentence, out)
    }

    fn split_and_collect(
        &self,
        sentence: &str,
        out: &mut Vec<ModelInput>,
    ) -> Result<(), EngineError> {
        let pieces = shorter(sentence);
        if pieces.is_empty() {
            return Err(EngineError::synthesis(format!(
                "too long to speak, and too short to split: {sentence}"
            )));
        }
        for piece in pieces {
            self.collect_utterances(&piece, out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn missing_model_path_returns_io_error() {
        let err = match ChibiEngine::from_paths(
            Path::new("/nonexistent/tts.gguf"),
            Path::new("/nonexistent/yomi.gguf"),
            None,
        ) {
            Ok(_) => panic!("expected missing model path to fail"),
            Err(err) => err,
        };
        assert_eq!(err.code, ErrorCode::IoOrModelLoad);
    }

    #[test]
    fn real_model_synthesis_produces_valid_24khz_wav() {
        let Ok(model_dir) = std::env::var("CHIBI_TTS_TEST_MODEL_DIR") else {
            return;
        };
        let dir = PathBuf::from(model_dir);
        let engine = ChibiEngine::from_paths(
            &dir.join("chibi-tts-tsukuyomi-int8.gguf"),
            &dir.join("chibi-yomi-int4.gguf"),
            Some(&dir.join("words.tsv")),
        )
        .expect("real models should load");

        assert_eq!(engine.sample_rate(), 24_000);
        assert!(engine.voices().iter().any(|v| v == "tsukuyomi"));

        let wav = engine
            .synthesize_wav(
                "こんにちは、今日は2026年12月27日です。お元気ですか？",
                SynthesisParams {
                    voice: Some("tsukuyomi"),
                    speed: 1.0,
                    pitch_shift: 0.0,
                    seed: 42,
                },
            )
            .expect("Japanese synthesis should succeed");

        assert!(wav.len() > 44);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let sr = u32::from_le_bytes(wav[24..28].try_into().unwrap());
        assert_eq!(sr, 24_000);
        let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
        assert_eq!(data_len, wav.len() - 44);
        assert!(data_len > 24_000);

        let has_nonzero = wav[44..]
            .chunks_exact(2)
            .any(|c| i16::from_le_bytes([c[0], c[1]]) != 0);
        assert!(has_nonzero);

        let syms: Vec<String> = ["<bos>", "k", "o", "N", "n", "i", "ch", "i", "w", "a", "_", "<eos>"]
            .into_iter()
            .map(String::from)
            .collect();
        let pitch = [0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0];
        let wav_l1 = engine
            .synthesize_layer1_wav(
                &syms,
                &pitch,
                SynthesisParams {
                    voice: Some("tsukuyomi"),
                    ..Default::default()
                },
            )
            .expect("layer1 synthesis should succeed");
        assert!(wav_l1.len() > 44);

        let err = engine
            .synthesize_wav(
                "こんにちは",
                SynthesisParams {
                    voice: Some("nonexistent_voice"),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidArgument);
    }
}
