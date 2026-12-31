use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use chibi_tts_ffi::{ChibiEngine, SynthesisParams, resolve_speed};
use serde::{Deserialize, Serialize};
use zh_frontend::{FrontendOutput, MiliYomiZh, ZhFrontend};

#[derive(Deserialize)]
struct InputItem {
    id: String,
    #[serde(default)]
    category: String,
    text: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    symbols: Option<Vec<String>>,
    #[serde(default)]
    tones: Option<Vec<u8>>,
}

#[derive(Serialize)]
struct ItemResult {
    id: String,
    category: String,
    text: String,
    voice: String,
    wav_path: String,
    symbols: Vec<String>,
    tones: Vec<u8>,
    pinyin: Vec<String>,
    n_tokens: usize,
    n_chunks: usize,
    g2p_ms: f64,
    audio_sec: f64,
    synth_ms_runs: Vec<f64>,
    synth_ms_median: f64,
    synth_ms_min: f64,
    synth_ms_max: f64,
    rtf_median: f64,
    rtf_p95_runs: f64,
}

#[derive(Serialize)]
struct RunReport {
    model_path: String,
    model_bytes: u64,
    film_path: Option<String>,
    film_bytes: Option<u64>,
    film_load_ms: f64,
    film_voice_name: Option<String>,
    film_license: Option<String>,
    yomi_model_path: Option<String>,
    yomi_load_ms: f64,
    input_layout: String,
    sample_rate: u32,
    voices: Vec<String>,
    voices_count: usize,
    frontend_load_ms: f64,
    model_load_ms: f64,
    speed: f32,
    threads: usize,
    warmup_runs: usize,
    measured_runs: usize,
    peak_rss_mib: f64,
    total_audio_sec: f64,
    wall_ms_runs: Vec<f64>,
    aggregate_rtf_median: f64,
    median_rtf_across_items: f64,
    p95_rtf_across_items: f64,
    mean_g2p_ms: f64,
    items: Vec<ItemResult>,
}

#[derive(Serialize)]
struct StageTensorFile {
    file: String,
    shape: Vec<usize>,
}

#[derive(Serialize)]
struct StageFiles {
    hidden: StageTensorFile,
    predicted: StageTensorFile,
    prosody: StageTensorFile,
    acoustic: StageTensorFile,
    audio: StageTensorFile,
}

#[derive(Serialize)]
struct StageDumpMeta {
    id: String,
    voice: String,
    symbols: Vec<String>,
    tones: Vec<u8>,
    speed: f32,
    seed: u32,
    sample_rate: u32,
    n_tokens: usize,
    n_frames: usize,
    channels: usize,
    n_samples: usize,
    durations: Vec<usize>,
    f0: Vec<f32>,
    files: StageFiles,
}

struct PreparedItem {
    item: InputItem,
    symbols: Vec<String>,
    tones: Vec<u8>,
    pinyin: Vec<String>,
    g2p_ms: f64,
    voice_name: String,
}

fn read_vm_hwm_mib() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn percentile(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = (s.len() - 1) as f64 * (p / 100.0);
    let lo = k.floor() as usize;
    let hi = (k.ceil() as usize).min(s.len() - 1);
    if lo == hi {
        s[lo]
    } else {
        s[lo] + (s[hi] - s[lo]) * (k - lo as f64)
    }
}

fn run_frontend(fe: &ZhFrontend, yomi: Option<&MiliYomiZh>, text: &str) -> FrontendOutput {
    if let Some(y) = yomi {
        fe.to_zh_l1_with_neural(text, y)
    } else {
        fe.frontend(text)
    }
}

fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let primary_seps = ['。', '！', '？', '；', '.', '!', '?', ';', '\n'];
    let secondary_seps = ['，', ',', '、', '：', ':', ' '];
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end_limit = (start + max_chars).min(chars.len());
        if end_limit == chars.len() {
            let s: String = chars[start..end_limit].iter().collect();
            if !s.trim().is_empty() {
                chunks.push(s);
            }
            break;
        }
        let min_cut = start + (max_chars / 3).max(1);
        let mut cut = None;
        for idx in (min_cut..end_limit).rev() {
            if primary_seps.contains(&chars[idx]) {
                cut = Some(idx + 1);
                break;
            }
        }
        if cut.is_none() {
            for idx in (min_cut..end_limit).rev() {
                if secondary_seps.contains(&chars[idx]) {
                    cut = Some(idx + 1);
                    break;
                }
            }
        }
        let next_start = cut.unwrap_or(end_limit);
        let s: String = chars[start..next_start].iter().collect();
        if !s.trim().is_empty() {
            chunks.push(s);
        }
        start = next_start;
    }
    if chunks.is_empty() {
        chunks.push(text.to_string());
    }
    chunks
}

fn concat_wav_bytes(wavs: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    if wavs.is_empty() {
        return Err("concat_wav_bytes: empty".to_owned());
    }
    if wavs.len() == 1 {
        return Ok(wavs[0].clone());
    }
    let mut header = wavs[0][..44].to_vec();
    let mut pcm = Vec::new();
    for w in wavs {
        if w.len() < 44 {
            return Err("concat_wav_bytes: invalid wav < 44 bytes".to_owned());
        }
        pcm.extend_from_slice(&w[44..]);
    }
    let data_size = pcm.len() as u32;
    let riff_size = data_size + 36;
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[40..44].copy_from_slice(&data_size.to_le_bytes());
    header.extend_from_slice(&pcm);
    Ok(header)
}

fn synth_with_chunk_fallback(
    engine: &ChibiEngine,
    fe: &ZhFrontend,
    yomi: Option<&MiliYomiZh>,
    text: &str,
    symbols: &[String],
    tones: &[u8],
    params: SynthesisParams<'_>,
) -> Result<(Vec<u8>, usize), String> {
    match engine.synthesize_layer1_wav(symbols, tones, params) {
        Ok(wav) => Ok((wav, 1)),
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("max_frames") || msg.contains("max_tokens") {
                for max_chars in [60usize, 35, 20] {
                    let parts = split_text_chunks(text, max_chars);
                    let mut wavs = Vec::with_capacity(parts.len());
                    let mut ok = true;
                    for part in &parts {
                        let res = run_frontend(fe, yomi, part);
                        match engine.synthesize_layer1_wav(&res.symbols, &res.tones, params) {
                            Ok(w) => wavs.push(w),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && !wavs.is_empty() {
                        return Ok((concat_wav_bytes(&wavs)?, parts.len()));
                    }
                }
            }
            Err(msg)
        }
    }
}

fn write_f32_bin(path: &Path, values: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, &raw)?;
    Ok(())
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut gguf_path: Option<PathBuf> = None;
    let mut film_path: Option<PathBuf> = None;
    let mut yomi_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut dump_stages_dir: Option<PathBuf> = None;
    let mut default_voice: Option<String> = None;
    let mut speed_override: Option<f32> = Some(1.0);
    let mut warmup_runs: usize = 1;
    let mut measured_runs: usize = 5;
    let mut seed: u32 = 0;
    let mut threads: usize = 1;
    let mut zero_noise: bool = false;
    let mut bench_hotswap: Option<Vec<PathBuf>> = None;

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--gguf" => gguf_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--film" => film_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--yomi-model" => yomi_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--input" => input_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--report" => report_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--dump-stages" => dump_stages_dir = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)),
            "--voice" => default_voice = Some(next_arg(&args, &mut i, flag)?.to_owned()),
            "--speed" => {
                let raw = next_arg(&args, &mut i, flag)?;
                if raw.eq_ignore_ascii_case("auto") || raw.eq_ignore_ascii_case("calibrated") {
                    speed_override = None;
                } else {
                    speed_override = Some(raw.parse()?);
                }
            }
            "--warmup" => warmup_runs = next_arg(&args, &mut i, flag)?.parse()?,
            "--runs" => measured_runs = next_arg(&args, &mut i, flag)?.parse()?,
            "--seed" => seed = next_arg(&args, &mut i, flag)?.parse()?,
            "--threads" => threads = next_arg(&args, &mut i, flag)?.parse()?,
            "--zero-noise" => zero_noise = true,
            "--bench-hotswap" => {
                let raw = next_arg(&args, &mut i, flag)?;
                let paths: Vec<PathBuf> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect();
                if paths.is_empty() {
                    return Err("--bench-hotswap requires at least one .film.gguf path".into());
                }
                bench_hotswap = Some(paths);
            }
            other => return Err(format!("unknown arg: {other}").into()),
        }
        i += 1;
    }

    if threads == 0 {
        return Err("--threads must be >= 1".into());
    }

    let gguf_path = gguf_path.ok_or("--gguf required")?;
    let input_path = input_path.ok_or("--input required")?;
    let out_dir = out_dir.ok_or("--out-dir required")?;
    let report_path = report_path.ok_or("--report required")?;

    fs::create_dir_all(&out_dir)?;
    if let Some(parent) = report_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if let Some(ref sd) = dump_stages_dir {
        fs::create_dir_all(sd)?;
    }

    let items: Vec<InputItem> = BufReader::new(File::open(&input_path)?)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l))
        .collect::<Result<Vec<_>, _>>()?;

    let t_fe = Instant::now();
    let fe = Arc::new(ZhFrontend::new());
    let frontend_load_ms = t_fe.elapsed().as_secs_f64() * 1000.0;

    let (yomi, yomi_load_ms) = if let Some(ref yp) = yomi_path {
        let t_y = Instant::now();
        let m = MiliYomiZh::from_file(yp)
            .map_err(|e| format!("MiliYomiZh::from_file failed: {e}"))?;
        (Arc::new(Some(m)), t_y.elapsed().as_secs_f64() * 1000.0)
    } else {
        (Arc::new(None), 0.0)
    };

    let t_load = Instant::now();
    let mut engine = ChibiEngine::from_paths_optional(&gguf_path, None, None)
        .map_err(|e| format!("ChibiEngine::from_paths_optional failed: {e}"))?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let model_bytes = fs::metadata(&gguf_path)?.len();

    if let Some(ref swap_paths) = bench_hotswap {
        let first = items.first().ok_or("--bench-hotswap requires at least one input item")?;
        let (syms, tones) = if let (Some(s), Some(t)) = (&first.symbols, &first.tones) {
            (s.clone(), t.clone())
        } else {
            let res = run_frontend(&fe, yomi.as_ref().as_ref(), &first.text);
            (res.symbols, res.tones)
        };
        let hs_speed = resolve_speed(speed_override, &first.text);
        let bare_voice = engine.voices().first().cloned();
        let bare_params = SynthesisParams {
            voice: bare_voice.as_deref(),
            speed: hs_speed,
            pitch_shift: 0.0,
            seed,
        };
        let bare_ref = engine.synthesize_layer1_wav(&syms, &tones, bare_params)?;
        let mut fresh_refs = Vec::with_capacity(swap_paths.len());
        let mut raw_blobs = Vec::with_capacity(swap_paths.len());
        for sp in swap_paths {
            raw_blobs.push(fs::read(sp)?);
            let fresh = ChibiEngine::from_paths_with_film(&gguf_path, sp, None, None)?;
            let vname = fresh.active_voice_name().map(str::to_owned);
            let p = SynthesisParams {
                voice: vname.as_deref(),
                speed: hs_speed,
                pitch_shift: 0.0,
                seed,
            };
            let wav = fresh.synthesize_layer1_wav(&syms, &tones, p)?;
            fresh_refs.push((vname.unwrap_or_default(), wav));
        }
        let mut idempotent = true;
        for (idx, sp) in swap_paths.iter().enumerate() {
            let vname = engine.load_film_adapter(sp)?.voice_name.clone();
            let p = SynthesisParams {
                voice: Some(vname.as_str()),
                speed: hs_speed,
                pitch_shift: 0.0,
                seed,
            };
            let wav = engine.synthesize_layer1_wav(&syms, &tones, p)?;
            if wav != fresh_refs[idx].1 {
                idempotent = false;
            }
        }
        engine.clear_film_adapter();
        let bare_after = engine.synthesize_layer1_wav(&syms, &tones, bare_params)?;
        if bare_after != bare_ref {
            idempotent = false;
        }
        if let Some(first_sp) = swap_paths.first() {
            let vname = engine.load_film_adapter(first_sp)?.voice_name.clone();
            let p = SynthesisParams {
                voice: Some(vname.as_str()),
                speed: hs_speed,
                pitch_shift: 0.0,
                seed,
            };
            let wav_reload = engine.synthesize_layer1_wav(&syms, &tones, p)?;
            if wav_reload != fresh_refs[0].1 {
                idempotent = false;
            }
        }
        for _ in 0..10 {
            for sp in swap_paths {
                let _ = engine.load_film_adapter(sp)?;
            }
        }
        let iters = 100usize;
        let mut disk_ms = Vec::with_capacity(iters);
        let mut mem_ms = Vec::with_capacity(iters);
        for k in 0..iters {
            let sp = &swap_paths[k % swap_paths.len()];
            let t0 = Instant::now();
            let _ = engine.load_film_adapter(sp)?;
            disk_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let blob = &raw_blobs[k % raw_blobs.len()];
            let t1 = Instant::now();
            let _ = engine.load_film_adapter_bytes(blob)?;
            mem_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        let summary = serde_json::json!({
            "trunk_path": gguf_path.display().to_string(),
            "trunk_bytes": model_bytes,
            "trunk_load_ms": model_load_ms,
            "adapters": swap_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "idempotent_bit_exact": idempotent,
            "iterations": iters,
            "disk_swap_ms_median": percentile(&disk_ms, 50.0),
            "disk_swap_ms_p95": percentile(&disk_ms, 95.0),
            "disk_swap_ms_max": disk_ms.iter().cloned().fold(0.0f64, f64::max),
            "mem_swap_ms_median": percentile(&mem_ms, 50.0),
            "mem_swap_ms_p95": percentile(&mem_ms, 95.0),
            "mem_swap_ms_max": mem_ms.iter().cloned().fold(0.0f64, f64::max),
            "peak_rss_mib": read_vm_hwm_mib(),
        });
        fs::write(&report_path, serde_json::to_string_pretty(&summary)?)?;
        println!(
            "HOTSWAP idempotent={} disk_med={:.4}ms disk_p95={:.4}ms mem_med={:.4}ms mem_p95={:.4}ms",
            idempotent,
            percentile(&disk_ms, 50.0),
            percentile(&disk_ms, 95.0),
            percentile(&mem_ms, 50.0),
            percentile(&mem_ms, 95.0),
        );
        if !idempotent {
            return Err("hot-swap idempotency check FAILED".into());
        }
        return Ok(());
    }

    let (film_bytes, film_load_ms, film_voice_name, film_license) = if let Some(ref fp) = film_path {
        let f_bytes = fs::metadata(fp)?.len();
        let t_film = Instant::now();
        let meta = engine
            .load_film_adapter(fp)
            .map_err(|e| format!("ChibiEngine::load_film_adapter failed: {e}"))?;
        let dt_ms = t_film.elapsed().as_secs_f64() * 1000.0;
        (
            Some(f_bytes),
            dt_ms,
            Some(meta.voice_name.clone()),
            Some(meta.license.clone()),
        )
    } else {
        (None, 0.0, None, None)
    };

    let engine = Arc::new(engine);
    let sample_rate = engine.sample_rate();

    let mut prepared_vec = Vec::with_capacity(items.len());
    for item in items {
        let (symbols, tones, pinyin, g2p_ms) =
            if let (Some(s), Some(t)) = (&item.symbols, &item.tones) {
                (s.clone(), t.clone(), Vec::new(), 0.0)
            } else {
                let t0 = Instant::now();
                let res = run_frontend(&fe, yomi.as_ref().as_ref(), &item.text);
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                (res.symbols, res.tones, res.pinyin, dt)
            };
        let voice_name = if let Some(ref fv) = film_voice_name {
            default_voice.clone().unwrap_or_else(|| fv.clone())
        } else {
            default_voice
                .clone()
                .or_else(|| item.voice.clone())
                .unwrap_or_else(|| engine.voices().first().cloned().unwrap_or_default())
        };
        prepared_vec.push(PreparedItem {
            item,
            symbols,
            tones,
            pinyin,
            g2p_ms,
            voice_name,
        });
    }
    let prepared = Arc::new(prepared_vec);

    if let Some(ref sd) = dump_stages_dir {
        let zero_buf = if zero_noise { vec![0.0f32; 3000 * engine.hop()] } else { Vec::new() };
        let noise_arg = if zero_noise { Some(zero_buf.as_slice()) } else { None };
        for p in prepared.iter() {
            let item_speed = resolve_speed(speed_override, &p.item.text);
            let params = SynthesisParams {
                voice: Some(p.voice_name.as_str()),
                speed: item_speed,
                pitch_shift: 0.0,
                seed,
            };
            let (out, stages) = engine
                .synthesize_layer1_stages(&p.symbols, &p.tones, params, None, noise_arg, None)
                .map_err(|e| format!("dump-stages failed for {}: {e}", p.item.id))?;
            let n_tokens = out.durations.len();
            let n_frames = out.f0.len();
            let channels = stages.hidden.len().checked_div(n_tokens).unwrap_or(0);
            let n_samples = out.audio.len();

            let f_hidden = format!("{}.hidden.f32", p.item.id);
            let f_predicted = format!("{}.predicted.f32", p.item.id);
            let f_prosody = format!("{}.prosody.f32", p.item.id);
            let f_acoustic = format!("{}.acoustic.f32", p.item.id);
            let f_audio = format!("{}.audio.f32", p.item.id);

            write_f32_bin(&sd.join(&f_hidden), &stages.hidden)?;
            write_f32_bin(&sd.join(&f_predicted), &stages.predicted)?;
            write_f32_bin(&sd.join(&f_prosody), &stages.prosody)?;
            write_f32_bin(&sd.join(&f_acoustic), &stages.acoustic)?;
            write_f32_bin(&sd.join(&f_audio), &out.audio)?;

            let meta = StageDumpMeta {
                id: p.item.id.clone(),
                voice: p.voice_name.clone(),
                symbols: p.symbols.clone(),
                tones: p.tones.clone(),
                speed: item_speed,
                seed,
                sample_rate,
                n_tokens,
                n_frames,
                channels,
                n_samples,
                durations: out.durations,
                f0: out.f0,
                files: StageFiles {
                    hidden: StageTensorFile { file: f_hidden, shape: vec![n_tokens, channels] },
                    predicted: StageTensorFile { file: f_predicted, shape: vec![n_tokens, 2] },
                    prosody: StageTensorFile { file: f_prosody, shape: vec![n_frames, 3] },
                    acoustic: StageTensorFile { file: f_acoustic, shape: vec![n_frames, channels] },
                    audio: StageTensorFile { file: f_audio, shape: vec![n_samples] },
                },
            };
            fs::write(
                sd.join(format!("{}.json", p.item.id)),
                serde_json::to_string_pretty(&meta)?,
            )?;
        }
    }

    if let Some(p) = prepared.first() {
        let item_speed = resolve_speed(speed_override, &p.item.text);
        let params = SynthesisParams {
            voice: Some(p.voice_name.as_str()),
            speed: item_speed,
            pitch_shift: 0.0,
            seed,
        };
        for _ in 0..warmup_runs {
            let _ = synth_with_chunk_fallback(
                &engine,
                &fe,
                yomi.as_ref().as_ref(),
                &p.item.text,
                &p.symbols,
                &p.tones,
                params,
            )
            .map_err(|e| format!("warmup failed: {e}"))?;
        }
    }

    let n_items = prepared.len();
    let mut per_item_runs: Vec<Vec<f64>> = vec![Vec::with_capacity(measured_runs); n_items];
    let mut saved_wavs: Vec<Option<(PathBuf, f64, usize)>> = vec![None; n_items];
    let mut wall_ms_runs: Vec<f64> = Vec::with_capacity(measured_runs);

    struct RunSlot {
        dt_ms: f64,
        saved: Option<(Vec<u8>, usize)>,
    }

    for run_idx in 0..measured_runs {
        let save_wav = run_idx == 0;
        let t_wall = Instant::now();
        let mut run_outputs: Vec<Option<RunSlot>> = (0..n_items).map(|_| None).collect();

        if threads == 1 {
            for (idx, p) in prepared.iter().enumerate() {
                let item_speed = resolve_speed(speed_override, &p.item.text);
                let params = SynthesisParams {
                    voice: Some(p.voice_name.as_str()),
                    speed: item_speed,
                    pitch_shift: 0.0,
                    seed,
                };
                let t0 = Instant::now();
                let (wav_bytes, n_chunks) = synth_with_chunk_fallback(
                    &engine,
                    &fe,
                    yomi.as_ref().as_ref(),
                    &p.item.text,
                    &p.symbols,
                    &p.tones,
                    params,
                )
                .map_err(|e| format!("synthesis failed for {}: {e}", p.item.id))?;
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                run_outputs[idx] = Some(RunSlot {
                    dt_ms,
                    saved: if save_wav { Some((wav_bytes, n_chunks)) } else { None },
                });
            }
        } else {
            let next_idx = Arc::new(AtomicUsize::new(0));
            let n_workers = threads.min(n_items.max(1));
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let engine = Arc::clone(&engine);
                let fe = Arc::clone(&fe);
                let yomi = Arc::clone(&yomi);
                let prepared = Arc::clone(&prepared);
                let next_idx = Arc::clone(&next_idx);
                handles.push(std::thread::spawn(move || -> Result<Vec<(usize, RunSlot)>, String> {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= prepared.len() {
                            break;
                        }
                        let p = &prepared[idx];
                        let item_speed = resolve_speed(speed_override, &p.item.text);
                        let params = SynthesisParams {
                            voice: Some(p.voice_name.as_str()),
                            speed: item_speed,
                            pitch_shift: 0.0,
                            seed,
                        };
                        let t0 = Instant::now();
                        let (wav_bytes, n_chunks) = synth_with_chunk_fallback(
                            &engine,
                            &fe,
                            yomi.as_ref().as_ref(),
                            &p.item.text,
                            &p.symbols,
                            &p.tones,
                            params,
                        )
                        .map_err(|e| format!("synthesis failed for {}: {e}", p.item.id))?;
                        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        local.push((
                            idx,
                            RunSlot {
                                dt_ms,
                                saved: if save_wav { Some((wav_bytes, n_chunks)) } else { None },
                            },
                        ));
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                let chunk = h
                    .join()
                    .map_err(|_| "worker thread panicked".to_owned())??;
                for (idx, slot) in chunk {
                    run_outputs[idx] = Some(slot);
                }
            }
        }
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        wall_ms_runs.push(wall_ms);

        for (idx, slot) in run_outputs.into_iter().enumerate() {
            let slot = slot.expect("every item must complete");
            per_item_runs[idx].push(slot.dt_ms);
            if let Some((wav_bytes, n_chunks)) = slot.saved {
                let pcm_samples = (wav_bytes.len().saturating_sub(44)) / 2;
                let audio_sec = pcm_samples as f64 / (sample_rate as f64);
                let wav_path = out_dir.join(format!("{}.wav", prepared[idx].item.id));
                fs::write(&wav_path, &wav_bytes)?;
                saved_wavs[idx] = Some((wav_path, audio_sec, n_chunks));
            }
        }
    }

    let mut results = Vec::with_capacity(n_items);
    let mut all_rtfs = Vec::with_capacity(n_items);
    let mut total_audio_sec = 0.0;
    let mut g2p_sum = 0.0;

    for (idx, p) in prepared.iter().enumerate() {
        let (wav_path, audio_sec, n_chunks) = saved_wavs[idx]
            .clone()
            .unwrap_or_else(|| (out_dir.join(format!("{}.wav", p.item.id)), 0.0, 0));
        let runs = &per_item_runs[idx];
        let med_ms = percentile(runs, 50.0);
        let min_ms = runs.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_ms = runs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let rtf_med = (med_ms / 1000.0) / audio_sec.max(1e-6);
        let rtf_p95 = (percentile(runs, 95.0) / 1000.0) / audio_sec.max(1e-6);
        all_rtfs.push(rtf_med);
        total_audio_sec += audio_sec;
        g2p_sum += p.g2p_ms;

        results.push(ItemResult {
            id: p.item.id.clone(),
            category: p.item.category.clone(),
            text: p.item.text.clone(),
            voice: p.voice_name.clone(),
            wav_path: wav_path.display().to_string(),
            n_tokens: p.symbols.len(),
            n_chunks,
            symbols: p.symbols.clone(),
            tones: p.tones.clone(),
            pinyin: p.pinyin.clone(),
            g2p_ms: p.g2p_ms,
            audio_sec,
            synth_ms_runs: runs.clone(),
            synth_ms_median: med_ms,
            synth_ms_min: min_ms,
            synth_ms_max: max_ms,
            rtf_median: rtf_med,
            rtf_p95_runs: rtf_p95,
        });
    }

    let aggregate_rtf_median = (percentile(&wall_ms_runs, 50.0) / 1000.0) / total_audio_sec.max(1e-6);

    let report = RunReport {
        model_path: Path::new(&gguf_path).display().to_string(),
        model_bytes,
        film_path: film_path.as_ref().map(|p| p.display().to_string()),
        film_bytes,
        film_load_ms,
        film_voice_name: film_voice_name.clone(),
        film_license: film_license.clone(),
        yomi_model_path: yomi_path.map(|p| p.display().to_string()),
        yomi_load_ms,
        input_layout: engine.input_layout().to_string(),
        sample_rate,
        voices: engine.voices().to_vec(),
        voices_count: engine.voices().len(),
        frontend_load_ms,
        model_load_ms,
        speed: speed_override.unwrap_or(0.0),
        threads,
        warmup_runs,
        measured_runs,
        peak_rss_mib: read_vm_hwm_mib(),
        total_audio_sec,
        wall_ms_runs,
        aggregate_rtf_median,
        median_rtf_across_items: percentile(&all_rtfs, 50.0),
        p95_rtf_across_items: percentile(&all_rtfs, 95.0),
        mean_g2p_ms: g2p_sum / (results.len().max(1) as f64),
        items: results,
    };

    fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "DONE {} (film={:?}, film_load={:.3}ms, threads={}): voices={:?}, load={:.2}ms, med_RTF={:.4}, agg_RTF={:.4}, p95_RTF={:.4}, peak_RSS={:.1}MiB, total_audio={:.2}s",
        gguf_path.file_name().unwrap_or_default().to_string_lossy(),
        report.film_voice_name,
        report.film_load_ms,
        report.threads,
        report.voices,
        report.model_load_ms,
        report.median_rtf_across_items,
        report.aggregate_rtf_median,
        report.p95_rtf_across_items,
        report.peak_rss_mib,
        report.total_audio_sec,
    );
    Ok(())
}
