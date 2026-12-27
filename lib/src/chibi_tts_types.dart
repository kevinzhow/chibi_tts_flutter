import 'dart:typed_data';

import 'package:meta/meta.dart';

/// File paths required to initialize a Chibi TTS engine.
@immutable
final class ChibiTtsModelPaths {
  const ChibiTtsModelPaths({
    required this.ttsGgufPath,
    required this.yomiGgufPath,
    this.wordsTsvPath,
  });

  /// Path to the `chibi-tts` GGUF voice model (e.g. `chibi-tts-tsukuyomi-int8.gguf`).
  final String ttsGgufPath;

  /// Path to the `chibi-yomi` GGUF reading & accent model (e.g. `chibi-yomi-int4.gguf`).
  final String yomiGgufPath;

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

/// Synthesized PCM_16 mono WAV output and metadata.
@immutable
final class ChibiTtsSynthesisResult {
  const ChibiTtsSynthesisResult({
    required this.wavBytes,
    required this.sampleRate,
    required this.duration,
  });

  /// Complete 44-byte RIFF PCM_16 mono WAV bytes.
  final Uint8List wavBytes;

  /// Audio sample rate in Hz (24,000 for stock `chibi-tts` models).
  final int sampleRate;

  /// Playback duration derived from PCM payload length and sample rate.
  final Duration duration;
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
