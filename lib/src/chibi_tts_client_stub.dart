import 'chibi_tts_types.dart';

/// Web-safe stub for [ChibiTtsEngine] when `dart:ffi` is unavailable.
final class ChibiTtsEngine {
  factory ChibiTtsEngine.create(
    ChibiTtsModelPaths paths, {
    String? libraryPath,
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  factory ChibiTtsEngine.createMandarin({
    required String ttsGgufPath,
    String? miliYomiZhGgufPath,
    String? libraryPath,
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  int get sampleRate => throw UnsupportedError(
    'chibi_tts_flutter is only supported on native platforms.',
  );

  List<String> get voices => throw UnsupportedError(
    'chibi_tts_flutter is only supported on native platforms.',
  );

  bool get isDisposed => true;

  ChibiTtsSynthesisResult synthesizeWav(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  ChibiTtsSynthesisResult synthesizeLayer1Wav(
    List<String> symbols,
    List<int> pitch, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  ChibiTtsSynthesisResult synthesizeWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  ChibiTtsSynthesisResult synthesizeLayer1WithTimestamps(
    List<String> symbols,
    List<int> pitch, {
    List<ChibiTtsLayer1Span> spans = const <ChibiTtsLayer1Span>[],
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  ChibiTtsSynthesisResult synthesizeMandarin(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  ChibiTtsSynthesisResult synthesizeMandarinWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  void dispose() {}
}

/// Web-safe stub for [ChibiTtsWorker] when `dart:ffi` is unavailable.
final class ChibiTtsWorker {
  static Future<ChibiTtsWorker> start(
    ChibiTtsModelPaths paths, {
    String? libraryPath,
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  static Future<ChibiTtsWorker> startMandarin({
    required String ttsGgufPath,
    String? miliYomiZhGgufPath,
    String? libraryPath,
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  int get sampleRate => throw UnsupportedError(
    'chibi_tts_flutter is only supported on native platforms.',
  );

  List<String> get voices => throw UnsupportedError(
    'chibi_tts_flutter is only supported on native platforms.',
  );

  bool get isDisposed => true;

  Future<ChibiTtsSynthesisResult> synthesizeWav(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<ChibiTtsSynthesisResult> synthesizeLayer1Wav(
    List<String> symbols,
    List<int> pitch, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<ChibiTtsSynthesisResult> synthesizeWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<ChibiTtsSynthesisResult> synthesizeLayer1WithTimestamps(
    List<String> symbols,
    List<int> pitch, {
    List<ChibiTtsLayer1Span> spans = const <ChibiTtsLayer1Span>[],
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<ChibiTtsSynthesisResult> synthesizeMandarin(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<ChibiTtsSynthesisResult> synthesizeMandarinWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) async {
    throw UnsupportedError(
      'chibi_tts_flutter is only supported on native platforms.',
    );
  }

  Future<void> dispose() async {}
}
