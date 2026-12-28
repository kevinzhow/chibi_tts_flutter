import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'chibi_tts_native_bindings.dart';
import 'chibi_tts_types.dart';

/// Synchronous FFI wrapper around a native `ChibiTtsHandle`.
///
/// For Flutter UI isolates, prefer [ChibiTtsWorker] so model loading and inference
/// run on a dedicated persistent background isolate.
final class ChibiTtsEngine {
  ChibiTtsEngine._(this._bindings, this._handle, this.sampleRate, this.voices);

  /// Loads the TTS + yomi GGUF models (and optional `words.tsv` dictionary).
  ///
  /// When [libraryPath] is null, resolves symbols via Dart Native Assets (`@Native`).
  factory ChibiTtsEngine.create(
    ChibiTtsModelPaths paths, {
    String? libraryPath,
  }) {
    final ChibiTtsBindings bindings = libraryPath == null
        ? const ChibiTtsNativeAssetBindings()
        : ChibiTtsDynamicLibraryBindings.open(libraryPath);

    return using((arena) {
      final ttsPtr = paths.ttsGgufPath.toNativeUtf8(allocator: arena);
      final yomiPtr = paths.yomiGgufPath != null
          ? paths.yomiGgufPath!.toNativeUtf8(allocator: arena)
          : nullptr;
      final wordsPtr = paths.wordsTsvPath != null
          ? paths.wordsTsvPath!.toNativeUtf8(allocator: arena)
          : nullptr;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final handle = bindings.create(ttsPtr, yomiPtr, wordsPtr, errOut);
      if (handle == nullptr) {
        final message = _takeErrorMessage(bindings, errOut.value);
        throw ChibiTtsException(message, code: 2);
      }

      return _fromHandle(bindings, handle);
    });
  }

  /// Loads a Mandarin (`zh-l1-1`) TTS GGUF model with an optional `mili-yomi-zh`
  /// neural polyphone and prosody GGUF model.
  ///
  /// When [miliYomiZhGgufPath] is null, runs the rule-only Mandarin frontend.
  /// When [libraryPath] is null, resolves symbols via Dart Native Assets (`@Native`).
  factory ChibiTtsEngine.createMandarin({
    required String ttsGgufPath,
    String? miliYomiZhGgufPath,
    String? libraryPath,
  }) {
    final ChibiTtsBindings bindings = libraryPath == null
        ? const ChibiTtsNativeAssetBindings()
        : ChibiTtsDynamicLibraryBindings.open(libraryPath);

    return using((arena) {
      final ttsPtr = ttsGgufPath.toNativeUtf8(allocator: arena);
      final yomiZhPtr = miliYomiZhGgufPath != null
          ? miliYomiZhGgufPath.toNativeUtf8(allocator: arena)
          : nullptr;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final handle = bindings.createMandarin(ttsPtr, yomiZhPtr, errOut);
      if (handle == nullptr) {
        final message = _takeErrorMessage(bindings, errOut.value);
        throw ChibiTtsException(message, code: 2);
      }

      return _fromHandle(bindings, handle);
    });
  }

  static ChibiTtsEngine _fromHandle(
    ChibiTtsBindings bindings,
    Pointer<ChibiTtsHandle> handle,
  ) {
    final sampleRate = bindings.sampleRate(handle);
    final voicesPtr = bindings.voicesCsv(handle);
    final List<String> voices;
    if (voicesPtr == nullptr) {
      voices = const <String>[];
    } else {
      try {
        final csv = voicesPtr.toDartString();
        voices = csv.isEmpty
            ? const <String>[]
            : List<String>.unmodifiable(csv.split(','));
      } finally {
        bindings.freeString(voicesPtr);
      }
    }

    return ChibiTtsEngine._(bindings, handle, sampleRate, voices);
  }

  final ChibiTtsBindings _bindings;
  Pointer<ChibiTtsHandle> _handle;

  /// Sample rate in Hz reported by the loaded voice model (e.g. `24000`).
  final int sampleRate;

  /// Available voice names reported by the loaded voice model.
  final List<String> voices;

  /// Whether [dispose] has been called and native resources released.
  bool get isDisposed => _handle == nullptr;

  /// Synthesizes Japanese [text] into a 44-byte RIFF PCM_16 mono WAV buffer.
  ChibiTtsSynthesisResult synthesizeWav(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    _ensureOpen();
    return using((arena) {
      final textPtr = text.toNativeUtf8(allocator: arena);
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeWav(
        _handle,
        textPtr,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavResult(outBuf.value, outLen.value);
    });
  }

  /// Synthesizes pre-tokenized layer-1 (`ja-l1-1`) [symbols] and [pitch] marks into WAV.
  ChibiTtsSynthesisResult synthesizeLayer1Wav(
    List<String> symbols,
    List<int> pitch, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    _ensureOpen();
    if (symbols.isEmpty) {
      throw const ChibiTtsException('symbols must not be empty', code: 1);
    }
    if (symbols.length != pitch.length) {
      throw ChibiTtsException(
        'symbols (${symbols.length}) and pitch (${pitch.length}) must have the same length',
        code: 1,
      );
    }
    return using((arena) {
      final csvPtr = symbols.join(',').toNativeUtf8(allocator: arena);
      final pitchPtr = arena<Uint8>(pitch.length);
      for (var i = 0; i < pitch.length; i++) {
        final value = pitch[i];
        if (value < 0 || value > 255) {
          throw ChibiTtsException(
            'pitch[$i]=$value is out of byte range 0..255',
            code: 1,
          );
        }
        pitchPtr[i] = value;
      }
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeLayer1Wav(
        _handle,
        csvPtr,
        pitchPtr,
        symbols.length,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavResult(outBuf.value, outLen.value);
    });
  }

  /// Synthesizes Japanese [text] into WAV audio paired with frame-accurate UTF-16 timing spans.
  ChibiTtsSynthesisResult synthesizeWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    _ensureOpen();
    return using((arena) {
      final textPtr = text.toNativeUtf8(allocator: arena);
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final outTimingsJson = arena<Pointer<Utf8>>()..value = nullptr;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeWavWithTimestamps(
        _handle,
        textPtr,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        outTimingsJson,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavAndTimingsResult(
        outBuf.value,
        outLen.value,
        outTimingsJson.value,
      );
    });
  }

  /// Synthesizes pre-tokenized layer-1 [symbols] and [pitch] marks into WAV audio paired with
  /// frame-accurate UTF-16 timing spans for caller-supplied [spans].
  ///
  /// Supports both `ja-l1-1` and `zh-l1-1` (including `,` symbols and `pitch` values `0..5`).
  ChibiTtsSynthesisResult synthesizeLayer1WithTimestamps(
    List<String> symbols,
    List<int> pitch, {
    List<ChibiTtsLayer1Span> spans = const <ChibiTtsLayer1Span>[],
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) {
    _ensureOpen();
    if (symbols.isEmpty) {
      throw const ChibiTtsException('symbols must not be empty', code: 1);
    }
    if (symbols.length != pitch.length) {
      throw ChibiTtsException(
        'symbols (${symbols.length}) and pitch (${pitch.length}) must have the same length',
        code: 1,
      );
    }
    return using((arena) {
      final symbolsJsonPtr = jsonEncode(symbols).toNativeUtf8(allocator: arena);
      final pitchPtr = arena<Uint8>(pitch.length);
      for (var i = 0; i < pitch.length; i++) {
        final value = pitch[i];
        if (value < 0 || value > 255) {
          throw ChibiTtsException(
            'pitch[$i]=$value is out of byte range 0..255',
            code: 1,
          );
        }
        pitchPtr[i] = value;
      }
      final spansJsonPtr = spans.isEmpty
          ? nullptr
          : jsonEncode(
              spans.map((s) => s.toJson()).toList(growable: false),
            ).toNativeUtf8(allocator: arena);
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final outTimingsJson = arena<Pointer<Utf8>>()..value = nullptr;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeLayer1WithTimestamps(
        _handle,
        symbolsJsonPtr,
        pitchPtr,
        symbols.length,
        spansJsonPtr,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        outTimingsJson,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavAndTimingsResult(
        outBuf.value,
        outLen.value,
        outTimingsJson.value,
      );
    });
  }

  /// Synthesizes Mandarin [text] into a 44-byte RIFF PCM_16 mono WAV buffer.
  ///
  /// Defaults to an empty voice name so the engine selects voice index 0.
  ChibiTtsSynthesisResult synthesizeMandarin(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) {
    _ensureOpen();
    return using((arena) {
      final textPtr = text.toNativeUtf8(allocator: arena);
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeMandarinWav(
        _handle,
        textPtr,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavResult(outBuf.value, outLen.value);
    });
  }

  /// Synthesizes Mandarin [text] into WAV audio paired with frame-accurate UTF-16 timing spans.
  ///
  /// Defaults to an empty voice name so the engine selects voice index 0.
  ChibiTtsSynthesisResult synthesizeMandarinWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) {
    _ensureOpen();
    return using((arena) {
      final textPtr = text.toNativeUtf8(allocator: arena);
      final voicePtr = options.voice.isEmpty
          ? nullptr
          : options.voice.toNativeUtf8(allocator: arena);
      final outBuf = arena<Pointer<Uint8>>()..value = nullptr;
      final outLen = arena<Size>()..value = 0;
      final outTimingsJson = arena<Pointer<Utf8>>()..value = nullptr;
      final errOut = arena<Pointer<Utf8>>()..value = nullptr;

      final rc = _bindings.synthesizeMandarinWithTimestamps(
        _handle,
        textPtr,
        voicePtr,
        options.speed,
        options.pitchShift,
        options.seed,
        outBuf,
        outLen,
        outTimingsJson,
        errOut,
      );

      if (rc != 0) {
        final message = _takeErrorMessage(_bindings, errOut.value);
        throw ChibiTtsException(message, code: rc);
      }

      return _copyWavAndTimingsResult(
        outBuf.value,
        outLen.value,
        outTimingsJson.value,
      );
    });
  }

  /// Releases the native engine and its owned model buffers. Safe to call multiple times.
  void dispose() {
    final handle = _handle;
    if (handle == nullptr) {
      return;
    }
    _handle = nullptr;
    _bindings.destroy(handle);
  }

  void _ensureOpen() {
    if (_handle == nullptr) {
      throw StateError('ChibiTtsEngine has already been disposed');
    }
  }

  ChibiTtsSynthesisResult _copyWavResult(Pointer<Uint8> ptr, int len) {
    if (ptr == nullptr || len <= 0) {
      throw const ChibiTtsException(
        'Native synthesis returned an empty buffer',
      );
    }
    try {
      final wavBytes = Uint8List.fromList(ptr.asTypedList(len));
      final duration = parseWavDuration(
        wavBytes,
        fallbackSampleRate: sampleRate,
      );
      return ChibiTtsSynthesisResult(
        wavBytes: wavBytes,
        sampleRate: sampleRate,
        duration: duration,
      );
    } finally {
      _bindings.freeBuffer(ptr, len);
    }
  }

  ChibiTtsSynthesisResult _copyWavAndTimingsResult(
    Pointer<Uint8> ptr,
    int len,
    Pointer<Utf8> timingsJsonPtr,
  ) {
    try {
      if (ptr == nullptr || len <= 0) {
        throw const ChibiTtsException(
          'Native synthesis returned an empty buffer',
        );
      }
      final wavBytes = Uint8List.fromList(ptr.asTypedList(len));
      final duration = parseWavDuration(
        wavBytes,
        fallbackSampleRate: sampleRate,
      );
      final List<ChibiTtsTimingSpan> timings;
      if (timingsJsonPtr == nullptr) {
        timings = const <ChibiTtsTimingSpan>[];
      } else {
        final rawJson = timingsJsonPtr.toDartString();
        final decoded = jsonDecode(rawJson) as List<Object?>;
        timings = List<ChibiTtsTimingSpan>.unmodifiable(
          decoded.map(
            (entry) =>
                ChibiTtsTimingSpan.fromJson(entry! as Map<String, Object?>),
          ),
        );
      }
      return ChibiTtsSynthesisResult(
        wavBytes: wavBytes,
        sampleRate: sampleRate,
        duration: duration,
        timings: timings,
      );
    } finally {
      if (ptr != nullptr && len > 0) {
        _bindings.freeBuffer(ptr, len);
      }
      if (timingsJsonPtr != nullptr) {
        _bindings.freeString(timingsJsonPtr);
      }
    }
  }

  static String _takeErrorMessage(
    ChibiTtsBindings bindings,
    Pointer<Utf8> errPtr,
  ) {
    if (errPtr != nullptr) {
      try {
        return errPtr.toDartString();
      } finally {
        bindings.freeString(errPtr);
      }
    }
    final last = bindings.lastError();
    if (last != nullptr) {
      return last.toDartString();
    }
    return 'Unknown native chibi_tts_ffi error';
  }
}

/// Persistent background isolate worker that keeps one [ChibiTtsEngine] warm across utterances.
///
/// Serializes synthesis calls inside the worker isolate so the caller isolate stays responsive
/// and GGUF models are never reloaded per utterance.
final class ChibiTtsWorker {
  ChibiTtsWorker._(
    this._isolate,
    this._commandPort,
    this._responsePort,
    this._exitPort,
    this._exitSub,
    this.sampleRate,
    this.voices,
  ) {
    _responseSub = _responsePort.listen(_onWorkerResponse);
    _exitSub.onData((_) => _onWorkerExited());
  }

  /// Spawns the background isolate and loads the models once inside it.
  static Future<ChibiTtsWorker> start(
    ChibiTtsModelPaths paths, {
    String? libraryPath,
  }) => _startWithInit(
    (replyPort) => _WorkerInit(
      replyPort: replyPort,
      ttsGgufPath: paths.ttsGgufPath,
      yomiGgufPath: paths.yomiGgufPath,
      wordsTsvPath: paths.wordsTsvPath,
      miliYomiZhGgufPath: null,
      mandarin: false,
      libraryPath: libraryPath,
    ),
  );

  /// Spawns the background isolate and loads a Mandarin (`zh-l1-1`) engine with an
  /// optional `mili-yomi-zh` neural polyphone model.
  static Future<ChibiTtsWorker> startMandarin({
    required String ttsGgufPath,
    String? miliYomiZhGgufPath,
    String? libraryPath,
  }) => _startWithInit(
    (replyPort) => _WorkerInit(
      replyPort: replyPort,
      ttsGgufPath: ttsGgufPath,
      yomiGgufPath: null,
      wordsTsvPath: null,
      miliYomiZhGgufPath: miliYomiZhGgufPath,
      mandarin: true,
      libraryPath: libraryPath,
    ),
  );

  static Future<ChibiTtsWorker> _startWithInit(
    _WorkerInit Function(SendPort replyPort) buildInit,
  ) async {
    final initPort = ReceivePort();
    final exitPort = ReceivePort();
    final initCompleter = Completer<Object?>();

    late final StreamSubscription<Object?> initSub;
    late final StreamSubscription<Object?> exitSub;
    initSub = initPort.listen((message) {
      if (!initCompleter.isCompleted) {
        initCompleter.complete(message);
      }
    });
    exitSub = exitPort.listen((_) {
      if (!initCompleter.isCompleted) {
        initCompleter.completeError(
          const ChibiTtsException(
            'ChibiTtsWorker isolate exited during startup',
          ),
        );
      }
    });

    final Isolate isolate;
    try {
      isolate = await Isolate.spawn<_WorkerInit>(
        _workerMain,
        buildInit(initPort.sendPort),
        onExit: exitPort.sendPort,
        debugName: 'chibi_tts_worker',
      );
    } catch (e) {
      await initSub.cancel();
      await exitSub.cancel();
      initPort.close();
      exitPort.close();
      rethrow;
    }

    final Object? initReply;
    try {
      initReply = await initCompleter.future;
    } catch (_) {
      await exitSub.cancel();
      exitPort.close();
      rethrow;
    } finally {
      await initSub.cancel();
      initPort.close();
    }

    if (initReply is _WorkerErrorReply) {
      await exitSub.cancel();
      exitPort.close();
      isolate.kill(priority: Isolate.immediate);
      throw ChibiTtsException(initReply.message, code: initReply.code);
    }

    if (initReply is! _WorkerReadyReply) {
      await exitSub.cancel();
      exitPort.close();
      isolate.kill(priority: Isolate.immediate);
      throw ChibiTtsException('Unexpected worker init reply: $initReply');
    }

    final responsePort = ReceivePort();
    initReply.commandPort.send(_AttachResponsePort(responsePort.sendPort));

    return ChibiTtsWorker._(
      isolate,
      initReply.commandPort,
      responsePort,
      exitPort,
      exitSub,
      initReply.sampleRate,
      List<String>.unmodifiable(initReply.voices),
    );
  }

  final Isolate _isolate;
  final SendPort _commandPort;
  final ReceivePort _responsePort;
  final ReceivePort _exitPort;
  late final StreamSubscription<Object?> _responseSub;
  final StreamSubscription<Object?> _exitSub;

  /// Sample rate in Hz reported by the loaded voice model.
  final int sampleRate;

  /// Available voice names reported by the loaded voice model.
  final List<String> voices;

  final Map<int, Completer<Object?>> _pending = <int, Completer<Object?>>{};
  int _nextRequestId = 1;
  bool _disposed = false;
  Future<void>? _disposeFuture;

  bool get isDisposed => _disposed;

  /// Synthesizes Japanese [text] on the background isolate.
  Future<ChibiTtsSynthesisResult> synthesizeWav(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeTextRequest(
        id: id,
        text: text,
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Synthesizes pre-tokenized layer-1 (`ja-l1-1`) [symbols] and [pitch] marks on the background isolate.
  Future<ChibiTtsSynthesisResult> synthesizeLayer1Wav(
    List<String> symbols,
    List<int> pitch, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeLayer1Request(
        id: id,
        symbols: List<String>.of(symbols),
        pitch: List<int>.of(pitch),
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Synthesizes Japanese [text] with frame-accurate UTF-16 timing spans on the background isolate.
  Future<ChibiTtsSynthesisResult> synthesizeWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeTextWithTimestampsRequest(
        id: id,
        text: text,
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Synthesizes pre-tokenized layer-1 [symbols] and [pitch] marks with caller-supplied [spans]
  /// on the background isolate.
  Future<ChibiTtsSynthesisResult> synthesizeLayer1WithTimestamps(
    List<String> symbols,
    List<int> pitch, {
    List<ChibiTtsLayer1Span> spans = const <ChibiTtsLayer1Span>[],
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeLayer1WithTimestampsRequest(
        id: id,
        symbols: List<String>.of(symbols),
        pitch: List<int>.of(pitch),
        spansJson: spans.map((s) => s.toJson()).toList(growable: false),
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Synthesizes Mandarin [text] on the background isolate.
  ///
  /// Defaults to an empty voice name so the engine selects voice index 0.
  Future<ChibiTtsSynthesisResult> synthesizeMandarin(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeMandarinRequest(
        id: id,
        text: text,
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Synthesizes Mandarin [text] with frame-accurate UTF-16 timing spans on the background isolate.
  ///
  /// Defaults to an empty voice name so the engine selects voice index 0.
  Future<ChibiTtsSynthesisResult> synthesizeMandarinWithTimestamps(
    String text, {
    ChibiTtsSynthesisOptions options = const ChibiTtsSynthesisOptions(
      voice: '',
    ),
  }) async {
    _ensureOpen();
    final id = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    _commandPort.send(
      _SynthesizeMandarinWithTimestampsRequest(
        id: id,
        text: text,
        voice: options.voice,
        speed: options.speed,
        pitchShift: options.pitchShift,
        seed: options.seed,
      ),
    );
    return (await completer.future) as ChibiTtsSynthesisResult;
  }

  /// Destroys the native handle and terminates the worker isolate cleanly. Safe to call multiple times.
  Future<void> dispose() {
    final existing = _disposeFuture;
    if (existing != null) {
      return existing;
    }
    _disposed = true;
    return _disposeFuture = _disposeInternal();
  }

  Future<void> _disposeInternal() async {
    final id = _nextRequestId++;
    final ack = Completer<Object?>();
    _pending[id] = ack;
    _commandPort.send(_ShutdownRequest(id: id));
    try {
      await ack.future.timeout(const Duration(seconds: 5));
    } catch (_) {
      // Ensure isolate teardown even if already exited.
    } finally {
      _failPending(StateError('ChibiTtsWorker was disposed'));
      await _responseSub.cancel();
      await _exitSub.cancel();
      _responsePort.close();
      _exitPort.close();
      _isolate.kill(priority: Isolate.immediate);
    }
  }

  void _ensureOpen() {
    if (_disposed) {
      throw StateError('ChibiTtsWorker has already been disposed');
    }
  }

  void _onWorkerResponse(Object? message) {
    if (message is _SynthesisSuccessReply) {
      final completer = _pending.remove(message.id);
      if (completer == null || completer.isCompleted) {
        return;
      }
      final wavBytes = message.wavTransfer.materialize().asUint8List();
      final timings = message.timingsJson == null
          ? const <ChibiTtsTimingSpan>[]
          : List<ChibiTtsTimingSpan>.unmodifiable(
              message.timingsJson!.map(ChibiTtsTimingSpan.fromJson),
            );
      completer.complete(
        ChibiTtsSynthesisResult(
          wavBytes: wavBytes,
          sampleRate: message.sampleRate,
          duration: Duration(microseconds: message.durationMicros),
          timings: timings,
        ),
      );
      return;
    }

    if (message is _RequestErrorReply) {
      final completer = _pending.remove(message.id);
      if (completer == null || completer.isCompleted) {
        return;
      }
      completer.completeError(
        ChibiTtsException(message.message, code: message.code),
      );
      return;
    }

    if (message is _ShutdownAckReply) {
      final completer = _pending.remove(message.id);
      if (completer != null && !completer.isCompleted) {
        completer.complete(null);
      }
    }
  }

  void _onWorkerExited() {
    _disposed = true;
    _failPending(
      const ChibiTtsException('ChibiTtsWorker isolate exited unexpectedly'),
    );
  }

  void _failPending(Object error) {
    if (_pending.isEmpty) {
      return;
    }
    final entries = _pending.values.toList(growable: false);
    _pending.clear();
    for (final completer in entries) {
      if (!completer.isCompleted) {
        completer.completeError(error);
      }
    }
  }
}

final class _WorkerInit {
  const _WorkerInit({
    required this.replyPort,
    required this.ttsGgufPath,
    required this.yomiGgufPath,
    required this.wordsTsvPath,
    required this.miliYomiZhGgufPath,
    required this.mandarin,
    required this.libraryPath,
  });

  final SendPort replyPort;
  final String ttsGgufPath;
  final String? yomiGgufPath;
  final String? wordsTsvPath;
  final String? miliYomiZhGgufPath;
  final bool mandarin;
  final String? libraryPath;
}

final class _WorkerReadyReply {
  const _WorkerReadyReply({
    required this.commandPort,
    required this.sampleRate,
    required this.voices,
  });

  final SendPort commandPort;
  final int sampleRate;
  final List<String> voices;
}

final class _WorkerErrorReply {
  const _WorkerErrorReply(this.message, {this.code});

  final String message;
  final int? code;
}

final class _AttachResponsePort {
  const _AttachResponsePort(this.responsePort);

  final SendPort responsePort;
}

final class _SynthesizeTextRequest {
  const _SynthesizeTextRequest({
    required this.id,
    required this.text,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final String text;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _SynthesizeLayer1Request {
  const _SynthesizeLayer1Request({
    required this.id,
    required this.symbols,
    required this.pitch,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final List<String> symbols;
  final List<int> pitch;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _SynthesizeTextWithTimestampsRequest {
  const _SynthesizeTextWithTimestampsRequest({
    required this.id,
    required this.text,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final String text;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _SynthesizeLayer1WithTimestampsRequest {
  const _SynthesizeLayer1WithTimestampsRequest({
    required this.id,
    required this.symbols,
    required this.pitch,
    required this.spansJson,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final List<String> symbols;
  final List<int> pitch;
  final List<Map<String, Object?>> spansJson;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _SynthesizeMandarinRequest {
  const _SynthesizeMandarinRequest({
    required this.id,
    required this.text,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final String text;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _SynthesizeMandarinWithTimestampsRequest {
  const _SynthesizeMandarinWithTimestampsRequest({
    required this.id,
    required this.text,
    required this.voice,
    required this.speed,
    required this.pitchShift,
    required this.seed,
  });

  final int id;
  final String text;
  final String voice;
  final double speed;
  final double pitchShift;
  final int seed;
}

final class _ShutdownRequest {
  const _ShutdownRequest({required this.id});

  final int id;
}

final class _SynthesisSuccessReply {
  const _SynthesisSuccessReply({
    required this.id,
    required this.wavTransfer,
    required this.sampleRate,
    required this.durationMicros,
    this.timingsJson,
  });

  final int id;
  final TransferableTypedData wavTransfer;
  final int sampleRate;
  final int durationMicros;
  final List<Map<String, Object?>>? timingsJson;
}

final class _RequestErrorReply {
  const _RequestErrorReply({
    required this.id,
    required this.message,
    this.code,
  });

  final int id;
  final String message;
  final int? code;
}

final class _ShutdownAckReply {
  const _ShutdownAckReply({required this.id});

  final int id;
}

void _workerMain(_WorkerInit init) {
  final ChibiTtsEngine engine;
  try {
    engine = init.mandarin
        ? ChibiTtsEngine.createMandarin(
            ttsGgufPath: init.ttsGgufPath,
            miliYomiZhGgufPath: init.miliYomiZhGgufPath,
            libraryPath: init.libraryPath,
          )
        : ChibiTtsEngine.create(
            ChibiTtsModelPaths(
              ttsGgufPath: init.ttsGgufPath,
              yomiGgufPath: init.yomiGgufPath,
              wordsTsvPath: init.wordsTsvPath,
            ),
            libraryPath: init.libraryPath,
          );
  } on ChibiTtsException catch (e) {
    init.replyPort.send(_WorkerErrorReply(e.message, code: e.code));
    return;
  } catch (e) {
    init.replyPort.send(_WorkerErrorReply(e.toString()));
    return;
  }

  final commandPort = ReceivePort();
  init.replyPort.send(
    _WorkerReadyReply(
      commandPort: commandPort.sendPort,
      sampleRate: engine.sampleRate,
      voices: List<String>.of(engine.voices),
    ),
  );

  SendPort? responsePort;

  commandPort.listen((message) {
    if (message is _AttachResponsePort) {
      responsePort = message.responsePort;
      return;
    }

    if (message is _SynthesizeTextRequest) {
      try {
        final result = engine.synthesizeWav(
          message.text,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _SynthesizeLayer1Request) {
      try {
        final result = engine.synthesizeLayer1Wav(
          message.symbols,
          message.pitch,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _SynthesizeTextWithTimestampsRequest) {
      try {
        final result = engine.synthesizeWithTimestamps(
          message.text,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
            timingsJson: result.timings
                .map((t) => t.toJson())
                .toList(growable: false),
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _SynthesizeLayer1WithTimestampsRequest) {
      try {
        final spans = message.spansJson
            .map(ChibiTtsLayer1Span.fromJson)
            .toList(growable: false);
        final result = engine.synthesizeLayer1WithTimestamps(
          message.symbols,
          message.pitch,
          spans: spans,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
            timingsJson: result.timings
                .map((t) => t.toJson())
                .toList(growable: false),
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _SynthesizeMandarinRequest) {
      try {
        final result = engine.synthesizeMandarin(
          message.text,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _SynthesizeMandarinWithTimestampsRequest) {
      try {
        final result = engine.synthesizeMandarinWithTimestamps(
          message.text,
          options: ChibiTtsSynthesisOptions(
            voice: message.voice,
            speed: message.speed,
            pitchShift: message.pitchShift,
            seed: message.seed,
          ),
        );
        responsePort?.send(
          _SynthesisSuccessReply(
            id: message.id,
            wavTransfer: TransferableTypedData.fromList(<Uint8List>[
              result.wavBytes,
            ]),
            sampleRate: result.sampleRate,
            durationMicros: result.duration.inMicroseconds,
            timingsJson: result.timings
                .map((t) => t.toJson())
                .toList(growable: false),
          ),
        );
      } on ChibiTtsException catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.message, code: e.code),
        );
      } catch (e) {
        responsePort?.send(
          _RequestErrorReply(id: message.id, message: e.toString()),
        );
      }
      return;
    }

    if (message is _ShutdownRequest) {
      engine.dispose();
      responsePort?.send(_ShutdownAckReply(id: message.id));
      commandPort.close();
    }
  });
}
