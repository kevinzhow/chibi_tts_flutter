# chibi_tts_flutter

Pure-Rust offline Japanese and Mandarin neural text-to-speech for Dart and Flutter.

`chibi_tts_flutter` wraps `chibi-yomi`, `zh_frontend` (with optional `mili-yomi-zh` neural polyphone disambiguation), and `chibi-tts` behind a C ABI (`chibi_tts_ffi`). Dart Native Assets (`hook/build.dart` and `native_toolchain_rust`) compile the native library automatically. The package has no C++ runtime dependencies, has no `sdk: flutter` dependency, and ships a web-safe stub when `dart:ffi` is unavailable. Android builds link with 16 KB ELF page alignment via `rust/.cargo/config.toml`.

## Installation

Add `chibi_tts_flutter` to `pubspec.yaml` as a git dependency:

```yaml
dependencies:
  chibi_tts_flutter:
    git:
      url: https://github.com/kevinzhow/chibi_tts_flutter.git
      ref: main
```

Build requirements for native targets:

- Dart SDK 3.10.0 or newer (with Native Assets support).
- Rust toolchain 1.97.1 (configured in `rust/rust-toolchain.toml`).

## Quick start

Use `ChibiTtsWorker` to keep one native engine warm on a dedicated background isolate. Call `dispose()` when your app no longer needs the engine.

```dart
import 'package:chibi_tts_flutter/chibi_tts_flutter.dart';

Future<void> main() async {
	final worker = await ChibiTtsWorker.start(
		const ChibiTtsModelPaths(
			ttsGgufPath: '/path/to/chibi-tts-tsukuyomi-int8.gguf',
			yomiGgufPath: '/path/to/chibi-yomi-int4.gguf',
			wordsTsvPath: '/path/to/words.tsv',
		),
	);

	try {
		final result = await worker.synthesizeWav(
			'こんにちは、つくよみちゃんです。',
			options: const ChibiTtsSynthesisOptions(
				voice: 'tsukuyomi',
				speed: 1.0,
				pitchShift: 0.0,
				seed: 0,
			),
		);
		// result.wavBytes contains a 44-byte RIFF PCM_16 mono WAV buffer.
		print('Synthesized ${result.duration.inMilliseconds} ms at ${result.sampleRate} Hz');
	} finally {
		await worker.dispose();
	}
}
```

For synchronous scripts or custom isolate management, use `ChibiTtsEngine.create(...)` directly.

## Mandarin quick start

Pass a `zh-l1-1` TTS GGUF file to `ChibiTtsWorker.startMandarin` to run the built-in rule-based `zh_frontend`. Pass `miliYomiZhGgufPath` as well to enable neural polyphone disambiguation and prosodic breaks with `mili-yomi-zh`.

```dart
import 'package:chibi_tts_flutter/chibi_tts_flutter.dart';

Future<void> main() async {
	final worker = await ChibiTtsWorker.startMandarin(
		ttsGgufPath: '/path/to/mili-tts-zh.gguf',
		miliYomiZhGgufPath: '/path/to/mili-yomi-zh.gguf', // Omit for rule-only mode.
	);

	try {
		final result = await worker.synthesizeMandarinWithTimestamps(
			'今天是2026年12月28日，我去银行办理业务。',
		);
		print('Synthesized ${result.duration.inMilliseconds} ms with ${result.timings.length} spans');
	} finally {
		await worker.dispose();
	}
}
```

For synchronous calls, use `ChibiTtsEngine.createMandarin(...)` with `synthesizeMandarin` or `synthesizeMandarinWithTimestamps`.

## Layer-1 synthesis

If your application runs its own Japanese reading and pitch accent frontend, pass pre-tokenized `ja-l1-1` symbols and pitch marks to `synthesizeLayer1Wav`.

```dart
const symbols = <String>[
	'<bos>', 'k', 'o', 'N', 'n', 'i', 'ch', 'i', 'w', 'a', '_', '<eos>',
];
const pitch = <int>[0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0];

final result = await worker.synthesizeLayer1Wav(
	symbols,
	pitch,
	options: const ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 1),
);
```

## Japanese singing

`singing::sing` (Rust) sings kana lyrics on a score with any `ja-l1-1` voice, such as those of
[simulacra-inc/chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts). Nothing is retrained. To try it:

```bash
cat > score.json <<'JSON'
{"voice": "mio", "bpm": 84, "lyrics": "うさぎ おいし かのやま",
 "notes": [[65, 1], [65, 1], [65, 1], [67, 1.5], [69, 0.5], [67, 1], [69, 1], [69, 1], [70, 1], [72, 2]]}
JSON
cd rust && cargo run --release --bin chibi_sing -- chibi-tts-int8.gguf ../score.json song.wav
```

A note is `[MIDI number, beats]`, and 0 is a rest. Each note takes one mora. `ー` holds the mora before it on to the next
note, `っ` belongs to the note before it, `(しん)` puts several morae on one note, and a space is a word boundary. Kana are
sung as written, so the particles は and へ are written わ and え.

## Platform support and model provisioning

| Platform | Status | Notes |
| --- | --- | --- |
| Android | Supported | Native Assets `cdylib` with 16 KB page alignment (`aarch64`, `x86_64`). |
| iOS | Supported | Native Assets `staticlib` (`aarch64`, simulator). |
| macOS | Supported | Native Assets `cdylib` (`aarch64`, `x86_64`). |
| Linux | Supported | Native Assets `cdylib` (`aarch64`, `x86_64`). |
| Windows | Supported | Native Assets `cdylib` (`x86_64`, `aarch64`). |
| Web | Stub | Exports the same API and throws `UnsupportedError`. |

This repository does not bundle GGUF model weights or dictionary files. Provision `chibi-tts` GGUF, `chibi-yomi` GGUF, and optional `words.tsv` files at runtime and pass their paths in `ChibiTtsModelPaths`. Comply with the license and attribution terms of the voice model you distribute.

## Running tests

Run the Rust workspace tests:

```bash
cargo test --manifest-path rust/Cargo.toml --workspace
```

Run Dart static analysis and unit tests (compiles and loads the native library via Native Assets without requiring model files):

```bash
dart pub get
dart analyze --fatal-infos
dart test -r expanded
```

To run the full synthesis and benchmark suite against local model files, set `CHIBI_TTS_TEST_MODEL_DIR` to a directory containing `chibi-tts-tsukuyomi-int8.gguf`, `chibi-yomi-int4.gguf`, and `words.tsv`:

```bash
CHIBI_TTS_TEST_MODEL_DIR=/path/to/models cargo test --manifest-path rust/Cargo.toml --workspace
CHIBI_TTS_TEST_MODEL_DIR=/path/to/models dart test -r expanded
```

To run the Mandarin `zh-l1-1` and `mili-yomi-zh` integration tests, set `CHIBI_TTS_TEST_ZH_GGUF` and optionally `CHIBI_TTS_TEST_MILI_YOMI_ZH_GGUF`:

```bash
CHIBI_TTS_TEST_ZH_GGUF=/path/to/mili-tts-zh.gguf \
CHIBI_TTS_TEST_MILI_YOMI_ZH_GGUF=/path/to/mili-yomi-zh.gguf \
cargo test --manifest-path rust/Cargo.toml --workspace

CHIBI_TTS_TEST_ZH_GGUF=/path/to/mili-tts-zh.gguf \
CHIBI_TTS_TEST_MILI_YOMI_ZH_GGUF=/path/to/mili-yomi-zh.gguf \
dart test -r expanded
```

## License and attribution

`chibi_tts_flutter` is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full license text and upstream attribution for the vendored `chibi-runtime` crates (`chibi-core`, `chibi-yomi`, and `chibi-tts`), as well as credit to [di404/lvdou-tts](https://github.com/di404/lvdou-tts) (MIT License) whose singing synthesis techniques inspired the singing-mode acoustic F0 conditioning and glottal-phase-synchronized breath noise modulation in `chibi-tts`.
