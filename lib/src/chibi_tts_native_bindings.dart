import 'dart:ffi';

import 'package:ffi/ffi.dart';

const String _assetId =
    'package:chibi_tts_flutter/src/chibi_tts_native_bindings.dart';

/// Opaque native handle for a loaded Chibi TTS engine.
final class ChibiTtsHandle extends Opaque {}

@Native<
  Pointer<ChibiTtsHandle> Function(
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_create', assetId: _assetId)
external Pointer<ChibiTtsHandle> _nativeCreate(
  Pointer<Utf8> ttsGgufPath,
  Pointer<Utf8> yomiGgufPath,
  Pointer<Utf8> wordsTsvPath,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Pointer<ChibiTtsHandle> Function(
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_create_mandarin', assetId: _assetId)
external Pointer<ChibiTtsHandle> _nativeCreateMandarin(
  Pointer<Utf8> ttsGgufPath,
  Pointer<Utf8> miliYomiZhGgufPath,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_mandarin_wav', assetId: _assetId)
external int _nativeSynthesizeMandarinWav(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> textUtf8,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_mandarin_with_timestamps', assetId: _assetId)
external int _nativeSynthesizeMandarinWithTimestamps(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> textUtf8,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> outTimingsJson,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_wav', assetId: _assetId)
external int _nativeSynthesizeWav(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> textUtf8,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Uint8>,
    Size,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_layer1_wav', assetId: _assetId)
external int _nativeSynthesizeLayer1Wav(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> symbolsCsvUtf8,
  Pointer<Uint8> pitchPtr,
  int symbolCount,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_wav_with_timestamps', assetId: _assetId)
external int _nativeSynthesizeWavWithTimestamps(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> textUtf8,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> outTimingsJson,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<
  Int32 Function(
    Pointer<ChibiTtsHandle>,
    Pointer<Utf8>,
    Pointer<Uint8>,
    Size,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Float,
    Float,
    Uint32,
    Pointer<Pointer<Uint8>>,
    Pointer<Size>,
    Pointer<Pointer<Utf8>>,
    Pointer<Pointer<Utf8>>,
  )
>(symbol: 'chibi_tts_synthesize_layer1_with_timestamps', assetId: _assetId)
external int _nativeSynthesizeLayer1WithTimestamps(
  Pointer<ChibiTtsHandle> handle,
  Pointer<Utf8> symbolsJsonUtf8,
  Pointer<Uint8> pitchPtr,
  int symbolCount,
  Pointer<Utf8> spansJsonUtf8,
  Pointer<Utf8> voiceUtf8,
  double speed,
  double pitchShift,
  int seed,
  Pointer<Pointer<Uint8>> outBuf,
  Pointer<Size> outLen,
  Pointer<Pointer<Utf8>> outTimingsJson,
  Pointer<Pointer<Utf8>> errOut,
);

@Native<Int32 Function(Pointer<ChibiTtsHandle>)>(
  symbol: 'chibi_tts_sample_rate',
  assetId: _assetId,
)
external int _nativeSampleRate(Pointer<ChibiTtsHandle> handle);

@Native<Pointer<Utf8> Function(Pointer<ChibiTtsHandle>)>(
  symbol: 'chibi_tts_voices_csv',
  assetId: _assetId,
)
external Pointer<Utf8> _nativeVoicesCsv(Pointer<ChibiTtsHandle> handle);

@Native<Void Function(Pointer<Uint8>, Size)>(
  symbol: 'chibi_tts_free_buffer',
  assetId: _assetId,
)
external void _nativeFreeBuffer(Pointer<Uint8> buf, int len);

@Native<Void Function(Pointer<Utf8>)>(
  symbol: 'chibi_tts_free_string',
  assetId: _assetId,
)
external void _nativeFreeString(Pointer<Utf8> ptr);

@Native<Void Function(Pointer<ChibiTtsHandle>)>(
  symbol: 'chibi_tts_destroy',
  assetId: _assetId,
)
external void _nativeDestroy(Pointer<ChibiTtsHandle> handle);

@Native<Pointer<Utf8> Function()>(
  symbol: 'chibi_tts_last_error',
  assetId: _assetId,
)
external Pointer<Utf8> _nativeLastError();

typedef _CreateNative = Pointer<ChibiTtsHandle> Function(
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Pointer<Utf8>>,
);
typedef _CreateDart = Pointer<ChibiTtsHandle> Function(
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Pointer<Utf8>>,
);

typedef _CreateMandarinNative = Pointer<ChibiTtsHandle> Function(
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Pointer<Utf8>>,
);
typedef _CreateMandarinDart = Pointer<ChibiTtsHandle> Function(
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Pointer<Utf8>>,
);

typedef _SynthesizeWavNative = Int32 Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Float,
  Float,
  Uint32,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
);
typedef _SynthesizeWavDart = int Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  double,
  double,
  int,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
);

typedef _SynthesizeLayer1WavNative = Int32 Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Uint8>,
  Size,
  Pointer<Utf8>,
  Float,
  Float,
  Uint32,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
);
typedef _SynthesizeLayer1WavDart = int Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Uint8>,
  int,
  Pointer<Utf8>,
  double,
  double,
  int,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
);

typedef _SynthesizeWavWithTimestampsNative = Int32 Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Float,
  Float,
  Uint32,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
  Pointer<Pointer<Utf8>>,
);
typedef _SynthesizeWavWithTimestampsDart = int Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  double,
  double,
  int,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
  Pointer<Pointer<Utf8>>,
);

typedef _SynthesizeLayer1WithTimestampsNative = Int32 Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Uint8>,
  Size,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Float,
  Float,
  Uint32,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
  Pointer<Pointer<Utf8>>,
);
typedef _SynthesizeLayer1WithTimestampsDart = int Function(
  Pointer<ChibiTtsHandle>,
  Pointer<Utf8>,
  Pointer<Uint8>,
  int,
  Pointer<Utf8>,
  Pointer<Utf8>,
  double,
  double,
  int,
  Pointer<Pointer<Uint8>>,
  Pointer<Size>,
  Pointer<Pointer<Utf8>>,
  Pointer<Pointer<Utf8>>,
);

typedef _SampleRateNative = Int32 Function(Pointer<ChibiTtsHandle>);
typedef _SampleRateDart = int Function(Pointer<ChibiTtsHandle>);

typedef _VoicesCsvNative = Pointer<Utf8> Function(Pointer<ChibiTtsHandle>);
typedef _VoicesCsvDart = Pointer<Utf8> Function(Pointer<ChibiTtsHandle>);

typedef _FreeBufferNative = Void Function(Pointer<Uint8>, Size);
typedef _FreeBufferDart = void Function(Pointer<Uint8>, int);

typedef _FreeStringNative = Void Function(Pointer<Utf8>);
typedef _FreeStringDart = void Function(Pointer<Utf8>);

typedef _DestroyNative = Void Function(Pointer<ChibiTtsHandle>);
typedef _DestroyDart = void Function(Pointer<ChibiTtsHandle>);

typedef _LastErrorNative = Pointer<Utf8> Function();
typedef _LastErrorDart = Pointer<Utf8> Function();

/// Low-level C ABI bindings for `chibi_tts_ffi`.
abstract interface class ChibiTtsBindings {
  Pointer<ChibiTtsHandle> create(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> yomiGgufPath,
    Pointer<Utf8> wordsTsvPath,
    Pointer<Pointer<Utf8>> errOut,
  );

  Pointer<ChibiTtsHandle> createMandarin(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> miliYomiZhGgufPath,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeMandarinWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeMandarinWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeLayer1Wav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsCsvUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeWavWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  );

  int synthesizeLayer1WithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsJsonUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> spansJsonUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  );

  int sampleRate(Pointer<ChibiTtsHandle> handle);

  Pointer<Utf8> voicesCsv(Pointer<ChibiTtsHandle> handle);

  void freeBuffer(Pointer<Uint8> buf, int len);

  void freeString(Pointer<Utf8> ptr);

  void destroy(Pointer<ChibiTtsHandle> handle);

  Pointer<Utf8> lastError();
}

/// Bindings backed by Dart Native Assets (`@Native`).
final class ChibiTtsNativeAssetBindings implements ChibiTtsBindings {
  const ChibiTtsNativeAssetBindings();

  @override
  Pointer<ChibiTtsHandle> create(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> yomiGgufPath,
    Pointer<Utf8> wordsTsvPath,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeCreate(ttsGgufPath, yomiGgufPath, wordsTsvPath, errOut);

  @override
  Pointer<ChibiTtsHandle> createMandarin(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> miliYomiZhGgufPath,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeCreateMandarin(ttsGgufPath, miliYomiZhGgufPath, errOut);

  @override
  int synthesizeMandarinWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeMandarinWav(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeMandarinWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeMandarinWithTimestamps(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int synthesizeWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeWav(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeLayer1Wav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsCsvUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeLayer1Wav(
    handle,
    symbolsCsvUtf8,
    pitchPtr,
    symbolCount,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeWavWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeWavWithTimestamps(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int synthesizeLayer1WithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsJsonUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> spansJsonUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _nativeSynthesizeLayer1WithTimestamps(
    handle,
    symbolsJsonUtf8,
    pitchPtr,
    symbolCount,
    spansJsonUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int sampleRate(Pointer<ChibiTtsHandle> handle) => _nativeSampleRate(handle);

  @override
  Pointer<Utf8> voicesCsv(Pointer<ChibiTtsHandle> handle) =>
      _nativeVoicesCsv(handle);

  @override
  void freeBuffer(Pointer<Uint8> buf, int len) => _nativeFreeBuffer(buf, len);

  @override
  void freeString(Pointer<Utf8> ptr) => _nativeFreeString(ptr);

  @override
  void destroy(Pointer<ChibiTtsHandle> handle) => _nativeDestroy(handle);

  @override
  Pointer<Utf8> lastError() => _nativeLastError();
}

/// Bindings loaded explicitly from a dynamic library path (`.so`, `.dylib`, `.dll`).
final class ChibiTtsDynamicLibraryBindings implements ChibiTtsBindings {
  ChibiTtsDynamicLibraryBindings._(DynamicLibrary library)
    : _create = library.lookupFunction<_CreateNative, _CreateDart>(
        'chibi_tts_create',
      ),
      _createMandarin = library
          .lookupFunction<_CreateMandarinNative, _CreateMandarinDart>(
            'chibi_tts_create_mandarin',
          ),
      _synthesizeWav = library
          .lookupFunction<_SynthesizeWavNative, _SynthesizeWavDart>(
            'chibi_tts_synthesize_wav',
          ),
      _synthesizeMandarinWav = library
          .lookupFunction<_SynthesizeWavNative, _SynthesizeWavDart>(
            'chibi_tts_synthesize_mandarin_wav',
          ),
      _synthesizeMandarinWithTimestamps = library
          .lookupFunction<
            _SynthesizeWavWithTimestampsNative,
            _SynthesizeWavWithTimestampsDart
          >('chibi_tts_synthesize_mandarin_with_timestamps'),
      _synthesizeLayer1Wav = library
          .lookupFunction<_SynthesizeLayer1WavNative, _SynthesizeLayer1WavDart>(
            'chibi_tts_synthesize_layer1_wav',
          ),
      _synthesizeWavWithTimestamps = library
          .lookupFunction<
            _SynthesizeWavWithTimestampsNative,
            _SynthesizeWavWithTimestampsDart
          >('chibi_tts_synthesize_wav_with_timestamps'),
      _synthesizeLayer1WithTimestamps = library
          .lookupFunction<
            _SynthesizeLayer1WithTimestampsNative,
            _SynthesizeLayer1WithTimestampsDart
          >('chibi_tts_synthesize_layer1_with_timestamps'),
      _sampleRate = library.lookupFunction<_SampleRateNative, _SampleRateDart>(
        'chibi_tts_sample_rate',
      ),
      _voicesCsv = library.lookupFunction<_VoicesCsvNative, _VoicesCsvDart>(
        'chibi_tts_voices_csv',
      ),
      _freeBuffer = library.lookupFunction<_FreeBufferNative, _FreeBufferDart>(
        'chibi_tts_free_buffer',
      ),
      _freeString = library.lookupFunction<_FreeStringNative, _FreeStringDart>(
        'chibi_tts_free_string',
      ),
      _destroy = library.lookupFunction<_DestroyNative, _DestroyDart>(
        'chibi_tts_destroy',
      ),
      _lastError = library.lookupFunction<_LastErrorNative, _LastErrorDart>(
        'chibi_tts_last_error',
      );

  factory ChibiTtsDynamicLibraryBindings.open(String libraryPath) =>
      ChibiTtsDynamicLibraryBindings._(DynamicLibrary.open(libraryPath));

  final _CreateDart _create;
  final _CreateMandarinDart _createMandarin;
  final _SynthesizeWavDart _synthesizeWav;
  final _SynthesizeWavDart _synthesizeMandarinWav;
  final _SynthesizeWavWithTimestampsDart _synthesizeMandarinWithTimestamps;
  final _SynthesizeLayer1WavDart _synthesizeLayer1Wav;
  final _SynthesizeWavWithTimestampsDart _synthesizeWavWithTimestamps;
  final _SynthesizeLayer1WithTimestampsDart _synthesizeLayer1WithTimestamps;
  final _SampleRateDart _sampleRate;
  final _VoicesCsvDart _voicesCsv;
  final _FreeBufferDart _freeBuffer;
  final _FreeStringDart _freeString;
  final _DestroyDart _destroy;
  final _LastErrorDart _lastError;

  @override
  Pointer<ChibiTtsHandle> create(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> yomiGgufPath,
    Pointer<Utf8> wordsTsvPath,
    Pointer<Pointer<Utf8>> errOut,
  ) => _create(ttsGgufPath, yomiGgufPath, wordsTsvPath, errOut);

  @override
  Pointer<ChibiTtsHandle> createMandarin(
    Pointer<Utf8> ttsGgufPath,
    Pointer<Utf8> miliYomiZhGgufPath,
    Pointer<Pointer<Utf8>> errOut,
  ) => _createMandarin(ttsGgufPath, miliYomiZhGgufPath, errOut);

  @override
  int synthesizeMandarinWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeMandarinWav(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeMandarinWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeMandarinWithTimestamps(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int synthesizeWav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeWav(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeLayer1Wav(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsCsvUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeLayer1Wav(
    handle,
    symbolsCsvUtf8,
    pitchPtr,
    symbolCount,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    errOut,
  );

  @override
  int synthesizeWavWithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> textUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeWavWithTimestamps(
    handle,
    textUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int synthesizeLayer1WithTimestamps(
    Pointer<ChibiTtsHandle> handle,
    Pointer<Utf8> symbolsJsonUtf8,
    Pointer<Uint8> pitchPtr,
    int symbolCount,
    Pointer<Utf8> spansJsonUtf8,
    Pointer<Utf8> voiceUtf8,
    double speed,
    double pitchShift,
    int seed,
    Pointer<Pointer<Uint8>> outBuf,
    Pointer<Size> outLen,
    Pointer<Pointer<Utf8>> outTimingsJson,
    Pointer<Pointer<Utf8>> errOut,
  ) => _synthesizeLayer1WithTimestamps(
    handle,
    symbolsJsonUtf8,
    pitchPtr,
    symbolCount,
    spansJsonUtf8,
    voiceUtf8,
    speed,
    pitchShift,
    seed,
    outBuf,
    outLen,
    outTimingsJson,
    errOut,
  );

  @override
  int sampleRate(Pointer<ChibiTtsHandle> handle) => _sampleRate(handle);

  @override
  Pointer<Utf8> voicesCsv(Pointer<ChibiTtsHandle> handle) => _voicesCsv(handle);

  @override
  void freeBuffer(Pointer<Uint8> buf, int len) => _freeBuffer(buf, len);

  @override
  void freeString(Pointer<Utf8> ptr) => _freeString(ptr);

  @override
  void destroy(Pointer<ChibiTtsHandle> handle) => _destroy(handle);

  @override
  Pointer<Utf8> lastError() => _lastError();
}
