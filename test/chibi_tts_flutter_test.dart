import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:chibi_tts_flutter/chibi_tts_flutter.dart';
import 'package:chibi_tts_flutter/src/chibi_tts_client_stub.dart' as stub;
import 'package:test/test.dart';

Uint8List _makeSyntheticWav({
  required int sampleRate,
  required int sampleCount,
}) {
  final dataBytes = sampleCount * 2;
  final bytes = Uint8List(44 + dataBytes);
  final view = ByteData.sublistView(bytes);
  bytes.setRange(0, 4, 'RIFF'.codeUnits);
  view.setUint32(4, 36 + dataBytes, Endian.little);
  bytes.setRange(8, 12, 'WAVE'.codeUnits);
  bytes.setRange(12, 16, 'fmt '.codeUnits);
  view.setUint32(16, 16, Endian.little);
  view.setUint16(20, 1, Endian.little);
  view.setUint16(22, 1, Endian.little);
  view.setUint32(24, sampleRate, Endian.little);
  view.setUint32(28, sampleRate * 2, Endian.little);
  view.setUint16(32, 2, Endian.little);
  view.setUint16(34, 16, Endian.little);
  bytes.setRange(36, 40, 'data'.codeUnits);
  view.setUint32(40, dataBytes, Endian.little);
  return bytes;
}

void _assertValidPcm16MonoWav(
  ChibiTtsSynthesisResult result, {
  required int expectedSampleRate,
}) {
  final wav = result.wavBytes;
  expect(wav.length, greaterThan(44));
  final view = ByteData.sublistView(wav);
  expect(String.fromCharCodes(wav.sublist(0, 4)), equals('RIFF'));
  expect(String.fromCharCodes(wav.sublist(8, 12)), equals('WAVE'));
  expect(String.fromCharCodes(wav.sublist(12, 16)), equals('fmt '));
  expect(view.getUint32(16, Endian.little), equals(16));
  expect(view.getUint16(20, Endian.little), equals(1)); // PCM
  expect(view.getUint16(22, Endian.little), equals(1)); // mono
  expect(view.getUint32(24, Endian.little), equals(expectedSampleRate));
  expect(view.getUint32(28, Endian.little), equals(expectedSampleRate * 2));
  expect(view.getUint16(32, Endian.little), equals(2));
  expect(view.getUint16(34, Endian.little), equals(16));
  expect(String.fromCharCodes(wav.sublist(36, 40)), equals('data'));

  final dataBytes = view.getUint32(40, Endian.little);
  expect(dataBytes, equals(wav.length - 44));
  expect(dataBytes % 2, equals(0));
  expect(result.sampleRate, equals(expectedSampleRate));
  expect(result.duration, greaterThan(Duration.zero));

  final sampleCount = dataBytes ~/ 2;
  var peak = 0;
  var sumSquares = 0.0;
  for (var i = 0; i < sampleCount; i++) {
    final sample = view.getInt16(44 + i * 2, Endian.little);
    final absVal = sample.abs();
    if (absVal > peak) {
      peak = absVal;
    }
    final normalized = sample / 32767.0;
    sumSquares += normalized * normalized;
  }
  final rms = math.sqrt(sumSquares / sampleCount);
  expect(peak, greaterThan(100));
  expect(peak, lessThanOrEqualTo(32767));
  expect(rms.isFinite, isTrue);
  expect(rms, greaterThan(0.001));
}

void main() {
  final libPath = Platform.environment['CHIBI_TTS_TEST_LIB_PATH'];
  final effectiveLibPath = (libPath != null && libPath.isNotEmpty)
      ? libPath
      : null;

  group('pure Dart types, WAV parsing, and web stub', () {
    test('default synthesis options target tsukuyomi at normal speed', () {
      const opts = ChibiTtsSynthesisOptions();
      expect(opts.voice, equals('tsukuyomi'));
      expect(opts.speed, equals(1.0));
      expect(opts.pitchShift, equals(0.0));
      expect(opts.seed, equals(0));
    });

    test('model paths value equality and hashCode', () {
      const a = ChibiTtsModelPaths(
        ttsGgufPath: '/tmp/tts.gguf',
        yomiGgufPath: '/tmp/yomi.gguf',
        wordsTsvPath: '/tmp/words.tsv',
      );
      const b = ChibiTtsModelPaths(
        ttsGgufPath: '/tmp/tts.gguf',
        yomiGgufPath: '/tmp/yomi.gguf',
        wordsTsvPath: '/tmp/words.tsv',
      );
      const c = ChibiTtsModelPaths(
        ttsGgufPath: '/tmp/other.gguf',
        yomiGgufPath: '/tmp/yomi.gguf',
      );
      const layer1Only = ChibiTtsModelPaths(ttsGgufPath: '/tmp/zh.gguf');
      expect(a, equals(b));
      expect(a.hashCode, equals(b.hashCode));
      expect(a, isNot(equals(c)));
      expect(layer1Only.yomiGgufPath, isNull);
      expect(a.toString(), contains('/tmp/tts.gguf'));
    });

    test('ChibiTtsTimingSpan and ChibiTtsLayer1Span JSON round-trip and equality', () {
      const timing = ChibiTtsTimingSpan(
        utf16Start: 2,
        utf16End: 5,
        startMs: 120,
        endMs: 460,
        text: '今日は',
      );
      final timingJson = timing.toJson();
      expect(
        timingJson,
        equals(<String, Object?>{
          'utf16_start': 2,
          'utf16_end': 5,
          'start_ms': 120,
          'end_ms': 460,
          'text': '今日は',
        }),
      );
      expect(ChibiTtsTimingSpan.fromJson(timingJson), equals(timing));
      expect(
        ChibiTtsTimingSpan.fromJson(timingJson).hashCode,
        equals(timing.hashCode),
      );
      expect(timing.toString(), contains('今日は'));

      const layer1Span = ChibiTtsLayer1Span(
        symbolStart: 1,
        symbolEnd: 5,
        utf16Start: 0,
        utf16End: 2,
        text: '你好',
      );
      final l1Json = layer1Span.toJson();
      expect(
        l1Json,
        equals(<String, Object?>{
          'symbol_start': 1,
          'symbol_end': 5,
          'utf16_start': 0,
          'utf16_end': 2,
          'text': '你好',
        }),
      );
      expect(ChibiTtsLayer1Span.fromJson(l1Json), equals(layer1Span));
      expect(
        ChibiTtsLayer1Span.fromJson(l1Json).hashCode,
        equals(layer1Span.hashCode),
      );
      expect(layer1Span.toString(), contains('你好'));

      final defaultResult = ChibiTtsSynthesisResult(
        wavBytes: _makeSyntheticWav(sampleRate: 24000, sampleCount: 24000),
        sampleRate: 24000,
        duration: const Duration(seconds: 1),
      );
      expect(defaultResult.timings, isEmpty);
    });

    test('ChibiTtsException formats with and without error code', () {
      const withCode = ChibiTtsException('failed to load', code: 2);
      const withoutCode = ChibiTtsException('generic failure');
      expect(withCode.toString(), equals('ChibiTtsException(code: 2): failed to load'));
      expect(withoutCode.toString(), equals('ChibiTtsException: generic failure'));
    });

    test(
      'parseWavDuration calculates exact duration and rejects malformed data',
      () {
        final wav = _makeSyntheticWav(sampleRate: 24000, sampleCount: 36000);
        final duration = parseWavDuration(wav, fallbackSampleRate: 24000);
        expect(duration, equals(const Duration(milliseconds: 1500)));

        expect(
          () => parseWavDuration(Uint8List(12), fallbackSampleRate: 24000),
          throwsA(isA<ChibiTtsException>()),
        );
        expect(
          () => parseWavDuration(Uint8List(64), fallbackSampleRate: 24000),
          throwsA(isA<ChibiTtsException>()),
        );
      },
    );

    test('web stub rejects native calls with UnsupportedError', () async {
      const paths = ChibiTtsModelPaths(
        ttsGgufPath: '/nonexistent/tts.gguf',
        yomiGgufPath: '/nonexistent/yomi.gguf',
      );
      expect(
        () => stub.ChibiTtsEngine.create(paths),
        throwsUnsupportedError,
      );
      expect(
        () => stub.ChibiTtsEngine.createMandarin(
          ttsGgufPath: '/nonexistent/zh.gguf',
          miliYomiZhGgufPath: '/nonexistent/mili_yomi_zh.gguf',
        ),
        throwsUnsupportedError,
      );
      await expectLater(
        stub.ChibiTtsWorker.start(paths),
        throwsUnsupportedError,
      );
      await expectLater(
        stub.ChibiTtsWorker.startMandarin(
          ttsGgufPath: '/nonexistent/zh.gguf',
          miliYomiZhGgufPath: '/nonexistent/mili_yomi_zh.gguf',
        ),
        throwsUnsupportedError,
      );
    });
  });

  group('native FFI library loading and error handling (no model weights)', () {
    test(
      'ChibiTtsEngine.create returns ChibiTtsException(code: 2) for missing GGUF paths',
      () {
        expect(
          () => ChibiTtsEngine.create(
            const ChibiTtsModelPaths(
              ttsGgufPath: '/nonexistent/chibi-tts.gguf',
              yomiGgufPath: '/nonexistent/chibi-yomi.gguf',
            ),
            libraryPath: effectiveLibPath,
          ),
          throwsA(
            isA<ChibiTtsException>()
                .having((e) => e.code, 'code', equals(2))
                .having((e) => e.message, 'message', isNotEmpty),
          ),
        );
      },
    );

    test(
      'ChibiTtsWorker.start returns ChibiTtsException(code: 2) for missing GGUF paths',
      () async {
        await expectLater(
          ChibiTtsWorker.start(
            const ChibiTtsModelPaths(
              ttsGgufPath: '/nonexistent/chibi-tts.gguf',
              yomiGgufPath: '/nonexistent/chibi-yomi.gguf',
            ),
            libraryPath: effectiveLibPath,
          ),
          throwsA(
            isA<ChibiTtsException>()
                .having((e) => e.code, 'code', equals(2))
                .having((e) => e.message, 'message', isNotEmpty),
          ),
        );
      },
    );

    test(
      'ChibiTtsEngine.createMandarin returns ChibiTtsException(code: 2) for missing GGUF paths',
      () {
        expect(
          () => ChibiTtsEngine.createMandarin(
            ttsGgufPath: '/nonexistent/mili-tts-zh.gguf',
            libraryPath: effectiveLibPath,
          ),
          throwsA(
            isA<ChibiTtsException>()
                .having((e) => e.code, 'code', equals(2))
                .having((e) => e.message, 'message', isNotEmpty),
          ),
        );
      },
    );

    test(
      'ChibiTtsWorker.startMandarin returns ChibiTtsException(code: 2) for missing GGUF paths',
      () async {
        await expectLater(
          ChibiTtsWorker.startMandarin(
            ttsGgufPath: '/nonexistent/mili-tts-zh.gguf',
            miliYomiZhGgufPath: '/nonexistent/mili-yomi-zh.gguf',
            libraryPath: effectiveLibPath,
          ),
          throwsA(
            isA<ChibiTtsException>()
                .having((e) => e.code, 'code', equals(2))
                .having((e) => e.message, 'message', isNotEmpty),
          ),
        );
      },
    );
  });

  final modelDir = Platform.environment['CHIBI_TTS_TEST_MODEL_DIR'];
  final skipReason = (modelDir == null || modelDir.isEmpty)
      ? 'Set CHIBI_TTS_TEST_MODEL_DIR (and optional CHIBI_TTS_TEST_LIB_PATH) to run real-model FFI tests.'
      : null;

  group('real-model ChibiTtsWorker FFI integration', () {
    late ChibiTtsModelPaths paths;
    ChibiTtsWorker? worker;

    setUpAll(() async {
      paths = ChibiTtsModelPaths(
        ttsGgufPath: '$modelDir/chibi-tts-tsukuyomi-int8.gguf',
        yomiGgufPath: '$modelDir/chibi-yomi-int4.gguf',
        wordsTsvPath: '$modelDir/words.tsv',
      );
      worker = await ChibiTtsWorker.start(
        paths,
        libraryPath: effectiveLibPath,
      );
    });

    tearDownAll(() async {
      await worker?.dispose();
    });

    test('reports 24kHz sample rate and tsukuyomi voice', () {
      expect(worker!.sampleRate, equals(24000));
      expect(worker!.voices, contains('tsukuyomi'));
      expect(worker!.isDisposed, isFalse);
    });

    test(
      'synthesizes greeting, question, numbers/dates, and multi-sentence paragraph',
      () async {
        final samples = <String, String>{
          'greeting': 'こんにちは、つくよみちゃんです。',
          'question': '今日はいい天気ですね。お元気ですか？',
          'numbers_and_dates': '今日は2026年12月27日、気温は15.5度です。',
          'multi_sentence_paragraph':
              '日本語の本を読むとき、音声で聞きながら文章を追うと理解が深まります。「次の一文も聞いてみよう！」と思ったら、すぐに再生できます。',
        };

        for (final entry in samples.entries) {
          final result = await worker!.synthesizeWav(
            entry.value,
            options: const ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 7),
          );
          _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
        }
      },
    );

    test('synthesizes pre-tokenized layer-1 ja-l1-1 symbols', () async {
      const symbols = <String>[
        '<bos>',
        'k',
        'o',
        'N',
        'n',
        'i',
        'ch',
        'i',
        'w',
        'a',
        '_',
        '<eos>',
      ];
      const pitch = <int>[0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0];

      final result = await worker!.synthesizeLayer1Wav(
        symbols,
        pitch,
        options: const ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 1),
      );
      _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
    });

    test(
      'throws ChibiTtsException on bad voice, invalid speed, empty text, and missing model',
      () async {
        await expectLater(
          worker!.synthesizeWav(
            'こんにちは',
            options: const ChibiTtsSynthesisOptions(voice: 'unknown_voice'),
          ),
          throwsA(
            isA<ChibiTtsException>().having((e) => e.code, 'code', equals(1)),
          ),
        );

        await expectLater(
          worker!.synthesizeWav(
            'こんにちは',
            options: const ChibiTtsSynthesisOptions(speed: 10.0),
          ),
          throwsA(
            isA<ChibiTtsException>().having((e) => e.code, 'code', equals(1)),
          ),
        );

        await expectLater(
          worker!.synthesizeWav('。。。'),
          throwsA(
            isA<ChibiTtsException>().having((e) => e.code, 'code', equals(3)),
          ),
        );

        await expectLater(
          ChibiTtsWorker.start(
            const ChibiTtsModelPaths(
              ttsGgufPath: '/nonexistent/chibi-tts.gguf',
              yomiGgufPath: '/nonexistent/chibi-yomi.gguf',
            ),
            libraryPath: effectiveLibPath,
          ),
          throwsA(
            isA<ChibiTtsException>().having((e) => e.code, 'code', equals(2)),
          ),
        );
      },
    );

    test(
      'worker lifecycle: idempotent dispose rejects subsequent calls',
      () async {
        final ephemeral = await ChibiTtsWorker.start(
          paths,
          libraryPath: effectiveLibPath,
        );
        final first = await ephemeral.synthesizeWav('テストです。');
        _assertValidPcm16MonoWav(first, expectedSampleRate: 24000);

        await ephemeral.dispose();
        expect(ephemeral.isDisposed, isTrue);
        // Second dispose must be a safe no-op.
        await ephemeral.dispose();

        await expectLater(ephemeral.synthesizeWav('テストです。'), throwsStateError);
      },
    );

    test(
      'benchmark: warmup + 5 runs through persistent Dart FFI worker',
      () async {
        const sentence = '日本語の本を読むとき、音声で聞きながら文章を追うと理解が深まります。';
        const opts = ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 42);

        // Warmup
        final warmup = await worker!.synthesizeWav(sentence, options: opts);
        _assertValidPcm16MonoWav(warmup, expectedSampleRate: 24000);

        final timingsMs = <double>[];
        var audioDurationMs = 0.0;
        for (var i = 0; i < 5; i++) {
          final sw = Stopwatch()..start();
          final res = await worker!.synthesizeWav(sentence, options: opts);
          sw.stop();
          _assertValidPcm16MonoWav(res, expectedSampleRate: 24000);
          timingsMs.add(sw.elapsedMicroseconds / 1000.0);
          audioDurationMs = res.duration.inMicroseconds / 1000.0;
        }

        final sorted = List<double>.of(timingsMs)..sort();
        final medianMs = sorted[sorted.length ~/ 2];
        final xrt = audioDurationMs / medianMs;
        // ignore: avoid_print
        print(
          'BENCHMARK_RESULT runs_ms=${timingsMs.map((v) => v.toStringAsFixed(1)).toList()} '
          'median_ms=${medianMs.toStringAsFixed(1)} '
          'min_ms=${sorted.first.toStringAsFixed(1)} '
          'max_ms=${sorted.last.toStringAsFixed(1)} '
          'audio_ms=${audioDurationMs.toStringAsFixed(1)} '
          'xrt=${xrt.toStringAsFixed(2)}x',
        );
        expect(medianMs, greaterThan(0));
        expect(audioDurationMs, greaterThan(0));
      },
    );

    test(
      'synthesizes multi-sentence Japanese with exact, zero-drift UTF-16 timestamps',
      () async {
        const text =
            '😀こんにちは、今日は2026年12月27日です。「１．５キロ歩いた！」と㈱テストのｶﾞｲﾄﾞが言った。';
        const opts = ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 42);

        final result = await worker!.synthesizeWithTimestamps(
          text,
          options: opts,
        );
        _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
        expect(result.timings, isNotEmpty);

        final totalMs = result.duration.inMilliseconds;
        for (var i = 0; i < result.timings.length; i++) {
          final span = result.timings[i];
          expect(span.utf16Start, greaterThanOrEqualTo(0));
          expect(span.utf16Start, lessThan(span.utf16End));
          expect(span.utf16End, lessThanOrEqualTo(text.length));
          expect(
            text.substring(span.utf16Start, span.utf16End),
            equals(span.text),
          );
          expect(span.startMs, lessThanOrEqualTo(span.endMs));
          expect(span.endMs, lessThanOrEqualTo(totalMs + 10));
          if (i > 0) {
            final prev = result.timings[i - 1];
            expect(prev.endMs, lessThanOrEqualTo(span.startMs));
            expect(prev.utf16End, lessThanOrEqualTo(span.utf16Start));
          }
        }
        expect(result.timings.last.endMs, lessThanOrEqualTo(totalMs));

        final joined = result.timings.map((t) => t.text).join();
        expect(joined, contains('今日'));
        expect(joined, contains('2026年12月27日'));
        expect(joined, contains('㈱'));
        expect(joined, contains('ｶﾞ'));

        const sentence1 = '😀こんにちは、今日は2026年12月27日です。';
        final s1Result = await worker!.synthesizeWithTimestamps(
          sentence1,
          options: opts,
        );
        final firstS2 = result.timings.firstWhere(
          (s) => s.utf16Start >= sentence1.length,
        );
        expect(
          firstS2.startMs,
          greaterThanOrEqualTo(s1Result.duration.inMilliseconds),
        );

        final syncEngine = ChibiTtsEngine.create(
          paths,
          libraryPath: effectiveLibPath,
        );
        try {
          final syncResult = syncEngine.synthesizeWithTimestamps(
            text,
            options: opts,
          );
          expect(syncResult.timings, equals(result.timings));
          expect(syncResult.duration, equals(result.duration));
        } finally {
          syncEngine.dispose();
        }
      },
    );

    test(
      'synthesizes Japanese layer-1 symbols with caller-supplied spans',
      () async {
        const original = 'こんにちは';
        const symbols = <String>[
          '<bos>',
          'k',
          'o',
          'N',
          'n',
          'i',
          'ch',
          'i',
          'w',
          'a',
          '_',
          '<eos>',
        ];
        const pitch = <int>[0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0];
        const spans = <ChibiTtsLayer1Span>[
          ChibiTtsLayer1Span(
            symbolStart: 1,
            symbolEnd: 10,
            utf16Start: 0,
            utf16End: 5,
            text: 'こんにちは',
          ),
        ];

        final result = await worker!.synthesizeLayer1WithTimestamps(
          symbols,
          pitch,
          spans: spans,
          options: const ChibiTtsSynthesisOptions(voice: 'tsukuyomi', seed: 1),
        );
        _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
        expect(result.timings, hasLength(1));
        final t = result.timings.single;
        expect(original.substring(t.utf16Start, t.utf16End), equals('こんにちは'));
        expect(t.startMs, greaterThan(0));
        expect(t.endMs, greaterThan(t.startMs));
        expect(t.endMs, lessThanOrEqualTo(result.duration.inMilliseconds));

        await expectLater(
          worker!.synthesizeLayer1WithTimestamps(
            symbols,
            pitch,
            spans: const <ChibiTtsLayer1Span>[
              ChibiTtsLayer1Span(
                symbolStart: 5,
                symbolEnd: 5,
                utf16Start: 0,
                utf16End: 1,
                text: 'bad',
              ),
            ],
          ),
          throwsA(
            isA<ChibiTtsException>().having((e) => e.code, 'code', equals(1)),
          ),
        );
      },
    );
  }, skip: skipReason);

  final zhGguf = Platform.environment['CHIBI_TTS_TEST_ZH_GGUF'];
  final zhSkipReason = (zhGguf == null || zhGguf.isEmpty)
      ? 'Set CHIBI_TTS_TEST_ZH_GGUF (and optional CHIBI_TTS_TEST_LIB_PATH) to run real-model Mandarin zh-l1-1 tests.'
      : null;

  group('real-model Mandarin zh-l1-1 layer-1 timestamps (optional yomi)', () {
    ChibiTtsWorker? zhWorker;

    setUpAll(() async {
      zhWorker = await ChibiTtsWorker.start(
        ChibiTtsModelPaths(ttsGgufPath: zhGguf!),
        libraryPath: effectiveLibPath,
      );
    });

    tearDownAll(() async {
      await zhWorker?.dispose();
    });

    test('loads without yomi and rejects raw text synthesis cleanly', () async {
      expect(zhWorker!.sampleRate, equals(24000));
      expect(
        zhWorker!.voices,
        anyOf(contains('suqing'), contains('luchuan')),
      );
      final zhVoice = zhWorker!.voices.firstWhere(
        (v) => v == 'suqing' || v == 'luchuan',
      );
      await expectLater(
        zhWorker!.synthesizeWithTimestamps(
          'こんにちは',
          options: ChibiTtsSynthesisOptions(voice: zhVoice),
        ),
        throwsA(
          isA<ChibiTtsException>().having((e) => e.code, 'code', equals(1)),
        ),
      );
    });

    test(
      'synthesizes Mandarin zh-l1-1 with comma symbol, tone 5, and exact word timestamps',
      () async {
        const original = '你好，今天天气真好啊！';
        const symbols = <String>[
          '<bos>',
          'n',
          'i',
          'h',
          'ao',
          ',',
          'j',
          'in',
          't',
          'ian',
          '#1',
          't',
          'ian',
          'q',
          'i',
          '#1',
          'zh',
          'en',
          'h',
          'ao',
          'a',
          '!',
          '<eos>',
        ];
        const pitch = <int>[
          0,
          2,
          2,
          3,
          3,
          0,
          1,
          1,
          1,
          1,
          0,
          1,
          1,
          4,
          4,
          0,
          1,
          1,
          3,
          3,
          5,
          0,
          0,
        ];
        const spans = <ChibiTtsLayer1Span>[
          ChibiTtsLayer1Span(
            symbolStart: 1,
            symbolEnd: 5,
            utf16Start: 0,
            utf16End: 2,
            text: '你好',
          ),
          ChibiTtsLayer1Span(
            symbolStart: 6,
            symbolEnd: 10,
            utf16Start: 3,
            utf16End: 5,
            text: '今天',
          ),
          ChibiTtsLayer1Span(
            symbolStart: 11,
            symbolEnd: 15,
            utf16Start: 5,
            utf16End: 7,
            text: '天气',
          ),
          ChibiTtsLayer1Span(
            symbolStart: 16,
            symbolEnd: 20,
            utf16Start: 7,
            utf16End: 9,
            text: '真好',
          ),
          ChibiTtsLayer1Span(
            symbolStart: 20,
            symbolEnd: 21,
            utf16Start: 9,
            utf16End: 10,
            text: '啊',
          ),
        ];

        final zhVoice = zhWorker!.voices.firstWhere(
          (v) => v == 'suqing' || v == 'luchuan',
        );
        final result = await zhWorker!.synthesizeLayer1WithTimestamps(
          symbols,
          pitch,
          spans: spans,
          options: ChibiTtsSynthesisOptions(
            voice: zhVoice,
            seed: 42,
          ),
        );
        _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
        expect(result.timings, hasLength(spans.length));

        final totalMs = result.duration.inMilliseconds;
        for (var i = 0; i < result.timings.length; i++) {
          final span = result.timings[i];
          expect(
            original.substring(span.utf16Start, span.utf16End),
            equals(span.text),
          );
          expect(span.startMs, lessThan(span.endMs));
          expect(span.endMs, lessThanOrEqualTo(totalMs));
          if (i > 0) {
            final prev = result.timings[i - 1];
            expect(prev.endMs, lessThanOrEqualTo(span.startMs));
            expect(prev.utf16End, lessThanOrEqualTo(span.utf16Start));
          }
        }
        expect(
          result.timings[1].startMs,
          greaterThan(result.timings[0].endMs),
        );
      },
    );
  }, skip: zhSkipReason);

  void assertMandarinTimings(String text, ChibiTtsSynthesisResult result) {
    _assertValidPcm16MonoWav(result, expectedSampleRate: 24000);
    expect(result.timings, isNotEmpty);
    final totalMs = result.duration.inMilliseconds;
    for (var i = 0; i < result.timings.length; i++) {
      final span = result.timings[i];
      expect(span.utf16Start, greaterThanOrEqualTo(0));
      expect(span.utf16Start, lessThan(span.utf16End));
      expect(span.utf16End, lessThanOrEqualTo(text.length));
      expect(
        text.substring(span.utf16Start, span.utf16End),
        equals(span.text),
      );
      expect(span.startMs, lessThanOrEqualTo(span.endMs));
      expect(span.endMs, lessThanOrEqualTo(totalMs));
      if (i > 0) {
        final prev = result.timings[i - 1];
        expect(prev.endMs, lessThanOrEqualTo(span.startMs));
        expect(prev.utf16End, lessThanOrEqualTo(span.utf16Start));
      }
    }
    expect(result.timings.last.endMs, lessThanOrEqualTo(totalMs));
  }

  group('real-model Mandarin rule-only frontend synthesis and timestamps', () {
    ChibiTtsWorker? mandarinWorker;

    setUpAll(() async {
      mandarinWorker = await ChibiTtsWorker.startMandarin(
        ttsGgufPath: zhGguf!,
        libraryPath: effectiveLibPath,
      );
    });

    tearDownAll(() async {
      await mandarinWorker?.dispose();
    });

    test('synthesizes multi-sentence Mandarin with emoji, dates, and exact UTF-16 timestamps', () async {
      expect(mandarinWorker!.sampleRate, equals(24000));
      expect(
        mandarinWorker!.voices,
        anyOf(contains('suqing'), contains('luchuan')),
      );

      const text = '😀你好，今天是2026年12月28日！天气真不错，我们去公园散步吧？';
      const opts = ChibiTtsSynthesisOptions(voice: '', seed: 42);

      final wavOnly = await mandarinWorker!.synthesizeMandarin(
        text,
        options: opts,
      );
      _assertValidPcm16MonoWav(wavOnly, expectedSampleRate: 24000);

      final result = await mandarinWorker!.synthesizeMandarinWithTimestamps(
        text,
        options: opts,
      );
      assertMandarinTimings(text, result);
      expect(result.wavBytes, equals(wavOnly.wavBytes));

      const sentence1 = '😀你好，今天是2026年12月28日！';
      final s1Result = await mandarinWorker!.synthesizeMandarinWithTimestamps(
        sentence1,
        options: opts,
      );
      final firstS2 = result.timings.firstWhere(
        (s) => s.utf16Start >= sentence1.length,
      );
      expect(
        firstS2.startMs,
        greaterThanOrEqualTo(s1Result.duration.inMilliseconds),
      );

      final syncEngine = ChibiTtsEngine.createMandarin(
        ttsGgufPath: zhGguf!,
        libraryPath: effectiveLibPath,
      );
      try {
        final syncResult = syncEngine.synthesizeMandarinWithTimestamps(
          text,
          options: opts,
        );
        expect(syncResult.timings, equals(result.timings));
        expect(syncResult.duration, equals(result.duration));
      } finally {
        syncEngine.dispose();
      }
    });

    test('rejects unpronounceable Mandarin text and bad mili-yomi-zh path', () async {
      await expectLater(
        mandarinWorker!.synthesizeMandarin('。。。'),
        throwsA(
          isA<ChibiTtsException>().having((e) => e.code, 'code', equals(3)),
        ),
      );
      await expectLater(
        ChibiTtsWorker.startMandarin(
          ttsGgufPath: zhGguf!,
          miliYomiZhGgufPath: '/nonexistent/mili_yomi_zh.gguf',
          libraryPath: effectiveLibPath,
        ),
        throwsA(
          isA<ChibiTtsException>().having((e) => e.code, 'code', equals(2)),
        ),
      );
    });
  }, skip: zhSkipReason);

  final miliYomiZhGguf =
      Platform.environment['CHIBI_TTS_TEST_MILI_YOMI_ZH_GGUF'];
  final neuralZhSkipReason = (zhGguf == null ||
          zhGguf.isEmpty ||
          miliYomiZhGguf == null ||
          miliYomiZhGguf.isEmpty)
      ? 'Set CHIBI_TTS_TEST_ZH_GGUF and CHIBI_TTS_TEST_MILI_YOMI_ZH_GGUF to run neural Mandarin tests.'
      : null;

  group('real-model Mandarin neural mili-yomi-zh synthesis and timestamps', () {
    ChibiTtsWorker? neuralWorker;

    setUpAll(() async {
      neuralWorker = await ChibiTtsWorker.startMandarin(
        ttsGgufPath: zhGguf!,
        miliYomiZhGgufPath: miliYomiZhGguf,
        libraryPath: effectiveLibPath,
      );
    });

    tearDownAll(() async {
      await neuralWorker?.dispose();
    });

    test('synthesizes polyphone and multi-sentence Mandarin with exact UTF-16 timestamps', () async {
      expect(neuralWorker!.sampleRate, equals(24000));
      expect(
        neuralWorker!.voices,
        anyOf(contains('suqing'), contains('luchuan')),
      );

      const text =
          '😀2026年12月28日，这把吉他弹得真好听，不是子弹！他把空调温度调低，准备调查原因。';
      const opts = ChibiTtsSynthesisOptions(voice: '', seed: 42);

      final wavOnly = await neuralWorker!.synthesizeMandarin(
        text,
        options: opts,
      );
      _assertValidPcm16MonoWav(wavOnly, expectedSampleRate: 24000);

      final result = await neuralWorker!.synthesizeMandarinWithTimestamps(
        text,
        options: opts,
      );
      assertMandarinTimings(text, result);
      expect(result.wavBytes, equals(wavOnly.wavBytes));

      const sentence1 = '😀2026年12月28日，这把吉他弹得真好听，不是子弹！';
      final s1Result = await neuralWorker!.synthesizeMandarinWithTimestamps(
        sentence1,
        options: opts,
      );
      final firstS2 = result.timings.firstWhere(
        (s) => s.utf16Start >= sentence1.length,
      );
      expect(
        firstS2.startMs,
        greaterThanOrEqualTo(s1Result.duration.inMilliseconds),
      );

      final syncEngine = ChibiTtsEngine.createMandarin(
        ttsGgufPath: zhGguf!,
        miliYomiZhGgufPath: miliYomiZhGguf,
        libraryPath: effectiveLibPath,
      );
      try {
        final syncResult = syncEngine.synthesizeMandarinWithTimestamps(
          text,
          options: opts,
        );
        expect(syncResult.timings, equals(result.timings));
        expect(syncResult.duration, equals(result.duration));
      } finally {
        syncEngine.dispose();
      }
    });
  }, skip: neuralZhSkipReason);
}
