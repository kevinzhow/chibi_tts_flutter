import 'dart:typed_data';

import 'package:meta/meta.dart';

/// File paths required to initialize a Chibi TTS engine.
@immutable
final class ChibiTtsModelPaths {
  const ChibiTtsModelPaths({
    required this.ttsGgufPath,
    this.yomiGgufPath,
    this.wordsTsvPath,
  });

  /// Path to the `chibi-tts` GGUF voice model (e.g. `chibi-tts-tsukuyomi-int8.gguf`).
  final String ttsGgufPath;

  /// Optional path to the `chibi-yomi` GGUF reading & accent model (e.g. `chibi-yomi-int4.gguf`).
  ///
  /// May be `null` for layer-1-only synthesis (such as Mandarin `zh-l1-1` models).
  final String? yomiGgufPath;

  /// Optional path to a `chibi-yomi` TSV dictionary (`words.tsv`).
  final String? wordsTsvPath;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ChibiTtsModelPaths &&
          other.ttsGgufPath == ttsGgufPath &&
          other.yomiGgufPath == yomiGgufPath &&
          other.wordsTsvPath == wordsTsvPath;

  @override
  int get hashCode => Object.hash(ttsGgufPath, yomiGgufPath, wordsTsvPath);

  @override
  String toString() =>
      'ChibiTtsModelPaths(ttsGgufPath: $ttsGgufPath, '
      'yomiGgufPath: $yomiGgufPath, wordsTsvPath: $wordsTsvPath)';
}

/// Synthesis parameters passed to the native engine.
@immutable
final class ChibiTtsSynthesisOptions {
  const ChibiTtsSynthesisOptions({
    this.voice = 'tsukuyomi',
    this.speed = 1.0,
    this.pitchShift = 0.0,
    this.seed = 0,
  });

  /// Voice name from the loaded TTS model (empty string selects voice index 0).
  final String voice;

  /// Speaking rate multiplier in `[0.25, 4.0]`.
  final double speed;

  /// Log-F0 pitch shift added before exponentiation.
  final double pitchShift;

  /// Deterministic RNG seed for vocoder noise.
  final int seed;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ChibiTtsSynthesisOptions &&
          other.voice == voice &&
          other.speed == speed &&
          other.pitchShift == pitchShift &&
          other.seed == seed;

  @override
  int get hashCode => Object.hash(voice, speed, pitchShift, seed);

  @override
  String toString() =>
      'ChibiTtsSynthesisOptions(voice: $voice, speed: $speed, '
      'pitchShift: $pitchShift, seed: $seed)';
}

/// Error raised by native `chibi_tts_ffi` calls.
final class ChibiTtsException implements Exception {
  const ChibiTtsException(this.message, {this.code});

  final String message;

  /// Native FFI error code when available (`1` invalid arg, `2` I/O or model load,
  /// `3` synthesis error, `4` internal panic).
  final int? code;

  @override
  String toString() => code == null
      ? 'ChibiTtsException: $message'
      : 'ChibiTtsException(code: $code): $message';
}

/// Frame-accurate timestamp mapped to UTF-16 code-unit offsets in the original text.
@immutable
final class ChibiTtsTimingSpan {
  const ChibiTtsTimingSpan({
    required this.utf16Start,
    required this.utf16End,
    required this.startMs,
    required this.endMs,
    required this.text,
  });

  factory ChibiTtsTimingSpan.fromJson(Map<String, Object?> json) {
    return ChibiTtsTimingSpan(
      utf16Start: ((json['utf16_start'] ?? json['utf16Start'])! as num).toInt(),
      utf16End: ((json['utf16_end'] ?? json['utf16End'])! as num).toInt(),
      startMs: ((json['start_ms'] ?? json['startMs'])! as num).toInt(),
      endMs: ((json['end_ms'] ?? json['endMs'])! as num).toInt(),
      text: json['text']! as String,
    );
  }

  /// Inclusive UTF-16 code-unit start offset in the caller's original string.
  final int utf16Start;

  /// Exclusive UTF-16 code-unit end offset in the caller's original string.
  final int utf16End;

  /// Inclusive audio start time in milliseconds.
  final int startMs;

  /// Exclusive audio end time in milliseconds.
  final int endMs;

  /// Exact slice of the caller's original string for `[utf16Start, utf16End)`.
  final String text;

  Map<String, Object?> toJson() => <String, Object?>{
    'utf16_start': utf16Start,
    'utf16_end': utf16End,
    'start_ms': startMs,
    'end_ms': endMs,
    'text': text,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ChibiTtsTimingSpan &&
          other.utf16Start == utf16Start &&
          other.utf16End == utf16End &&
          other.startMs == startMs &&
          other.endMs == endMs &&
          other.text == text;

  @override
  int get hashCode => Object.hash(utf16Start, utf16End, startMs, endMs, text);

  @override
  String toString() =>
      'ChibiTtsTimingSpan(utf16Start: $utf16Start, utf16End: $utf16End, '
      'startMs: $startMs, endMs: $endMs, text: $text)';
}

/// Caller-supplied mapping from a contiguous layer-1 symbol range `[symbolStart, symbolEnd)`
/// to UTF-16 code-unit offsets `[utf16Start, utf16End)` in the caller's original text.
@immutable
final class ChibiTtsLayer1Span {
  const ChibiTtsLayer1Span({
    required this.symbolStart,
    required this.symbolEnd,
    required this.utf16Start,
    required this.utf16End,
    required this.text,
  });

  factory ChibiTtsLayer1Span.fromJson(Map<String, Object?> json) {
    return ChibiTtsLayer1Span(
      symbolStart: ((json['symbol_start'] ?? json['symbolStart'])! as num)
          .toInt(),
      symbolEnd: ((json['symbol_end'] ?? json['symbolEnd'])! as num).toInt(),
      utf16Start: ((json['utf16_start'] ?? json['utf16Start'])! as num).toInt(),
      utf16End: ((json['utf16_end'] ?? json['utf16End'])! as num).toInt(),
      text: json['text']! as String,
    );
  }

  /// Inclusive index into the layer-1 `symbols` list.
  final int symbolStart;

  /// Exclusive index into the layer-1 `symbols` list.
  final int symbolEnd;

  /// Inclusive UTF-16 code-unit start offset in the caller's original string.
  final int utf16Start;

  /// Exclusive UTF-16 code-unit end offset in the caller's original string.
  final int utf16End;

  /// Text slice associated with this span.
  final String text;

  Map<String, Object?> toJson() => <String, Object?>{
    'symbol_start': symbolStart,
    'symbol_end': symbolEnd,
    'utf16_start': utf16Start,
    'utf16_end': utf16End,
    'text': text,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ChibiTtsLayer1Span &&
          other.symbolStart == symbolStart &&
          other.symbolEnd == symbolEnd &&
          other.utf16Start == utf16Start &&
          other.utf16End == utf16End &&
          other.text == text;

  @override
  int get hashCode =>
      Object.hash(symbolStart, symbolEnd, utf16Start, utf16End, text);

  @override
  String toString() =>
      'ChibiTtsLayer1Span(symbolStart: $symbolStart, symbolEnd: $symbolEnd, '
      'utf16Start: $utf16Start, utf16End: $utf16End, text: $text)';
}

/// Synthesized PCM_16 mono WAV output and metadata.
@immutable
final class ChibiTtsSynthesisResult {
  const ChibiTtsSynthesisResult({
    required this.wavBytes,
    required this.sampleRate,
    required this.duration,
    this.timings = const <ChibiTtsTimingSpan>[],
  });

  /// Complete 44-byte RIFF PCM_16 mono WAV bytes.
  final Uint8List wavBytes;

  /// Audio sample rate in Hz (24,000 for stock `chibi-tts` models).
  final int sampleRate;

  /// Playback duration derived from PCM payload length and sample rate.
  final Duration duration;

  /// Frame-accurate UTF-16 timing spans when synthesized with timestamps.
  final List<ChibiTtsTimingSpan> timings;
}

/// Computes playback duration from a standard 44-byte PCM_16 mono RIFF WAV buffer.
Duration parseWavDuration(
  Uint8List wavBytes, {
  required int fallbackSampleRate,
}) {
  if (wavBytes.length < 44) {
    throw ChibiTtsException(
      'Invalid WAV buffer: expected at least 44 bytes, got ${wavBytes.length}',
    );
  }
  final data = ByteData.sublistView(wavBytes);
  final isRiff =
      wavBytes[0] == 0x52 &&
      wavBytes[1] == 0x49 &&
      wavBytes[2] == 0x46 &&
      wavBytes[3] == 0x46;
  final isWave =
      wavBytes[8] == 0x57 &&
      wavBytes[9] == 0x41 &&
      wavBytes[10] == 0x56 &&
      wavBytes[11] == 0x45;
  if (!isRiff || !isWave) {
    throw const ChibiTtsException(
      'Invalid WAV header: missing RIFF/WAVE magic',
    );
  }
  final channels = data.getUint16(22, Endian.little);
  final headerSampleRate = data.getUint32(24, Endian.little);
  final bitsPerSample = data.getUint16(34, Endian.little);
  final dataBytes = data.getUint32(40, Endian.little);
  final sampleRate = headerSampleRate > 0
      ? headerSampleRate
      : fallbackSampleRate;
  final bytesPerFrame = channels * (bitsPerSample ~/ 8);
  if (sampleRate <= 0 || bytesPerFrame <= 0) {
    throw const ChibiTtsException('Invalid WAV format fields');
  }
  final frames = dataBytes ~/ bytesPerFrame;
  final microseconds = (frames * Duration.microsecondsPerSecond) ~/ sampleRate;
  return Duration(microseconds: microseconds);
}
