import type {
  AppEventMap,
  AudioDeviceInfo,
  AppSettings,
  AppSnapshot,
  BenchmarkResult,
  RuntimeStatus,
  SubtitleUpdate,
} from "./domain";
import { DEFAULT_SETTINGS } from "./domain";

type EventName = keyof AppEventMap;
type Unlisten = () => void;

export interface AppTransport {
  getAppSnapshot(): Promise<AppSnapshot>;
  listAudioInputDevices(): Promise<AudioDeviceInfo[]>;
  listAudioOutputDevices(): Promise<AudioDeviceInfo[]>;
  saveSettings(settings: AppSettings): Promise<void>;
  applySettings(settings: AppSettings): Promise<AppSnapshot>;
  startSession(): Promise<RuntimeStatus>;
  stopSession(): Promise<RuntimeStatus>;
  setOverlayState(state: { locked?: boolean; visible?: boolean }): Promise<void>;
  runBenchmark(settings: AppSettings): Promise<BenchmarkResult>;
  injectDemoSubtitle(): Promise<void>;
  listen<K extends EventName>(event: K, handler: (payload: AppEventMap[K]) => void): Promise<Unlisten>;
}

const demoSubtitle: SubtitleUpdate = {
  committedSource: "I’ll send you the document tomorrow.",
  unstableSource: " [モックデモ] Please take a look when you have time.",
  committedTranslation: "明日、その資料を送ります。お時間のあるときにご確認ください。",
  detectedLanguage: { kind: "non_japanese", code: "en" },
  isSpeaking: true,
  generationId: 1,
  sequence: 1,
};

const idleRuntime: RuntimeStatus = {
  phase: "idle",
  isRunning: false,
  generationId: 0,
  activeSpeechBackend: "mock",
  activeTranslationBackend: "mock",
  sttRtf: null,
  translationMs: null,
  queueDepth: 0,
  error: null,
};

const mockAudioInputDevices: AudioDeviceInfo[] = [
  { id: "mock-default-microphone", name: "既定のマイク", isDefault: true },
  { id: "mock-usb-microphone", name: "USB Microphone", isDefault: false },
];

const mockAudioOutputDevices: AudioDeviceInfo[] = [
  { id: "mock-default-speakers", name: "既定のスピーカー", isDefault: true },
  { id: "mock-headphones", name: "Headphones", isDefault: false },
];

function createMockSnapshot(): AppSnapshot {
  return {
    settings: structuredClone(DEFAULT_SETTINGS),
    hardware: {
      os: "windows",
      architecture: "x86_64",
      cpuName: "Intel Core Ultra 7 155U",
      logicalCores: 14,
      totalMemoryMb: 65_536,
      availableMemoryMb: 48_320,
      isOnBattery: false,
      gpus: [{
        name: "Intel Graphics",
        vendor: "intel",
        dedicatedMemoryMb: null,
        supportsCuda: false,
        supportsMetal: false,
        supportsOpenvino: true,
      }],
      npus: [{ name: "Intel AI Boost", vendor: "intel", supportsOpenvino: true }],
      detectionWarnings: [],
    },
    capabilities: {
      speechBackends: [
        { backend: "mock", available: true, implemented: true, reason: null },
        { backend: "openvino_npu", available: true, implemented: false, reason: "推論workerの追加後に利用できます" },
        { backend: "openvino_gpu", available: true, implemented: false, reason: "推論workerの追加後に利用できます" },
        { backend: "whisper_cpp_cpu", available: true, implemented: false, reason: "whisper.cppモデルが必要です" },
        { backend: "whisper_cpp_cuda", available: false, implemented: false, reason: "CUDA GPUがありません" },
        { backend: "whisper_cpp_metal", available: false, implemented: false, reason: "macOS専用です" },
      ],
      translationBackends: [
        { backend: "mock", available: true, implemented: true, reason: null },
        { backend: "ctranslate2_cpu", available: true, implemented: false, reason: "推論workerの追加後に利用できます" },
        { backend: "ctranslate2_cuda", available: false, implemented: false, reason: "CUDA GPUがありません" },
        { backend: "disabled", available: true, implemented: true, reason: null },
      ],
    },
    runtime: { ...idleRuntime },
    subtitle: { ...demoSubtitle },
  };
}

class MockTransport implements AppTransport {
  private snapshot = createMockSnapshot();
  private listeners = new Map<EventName, Set<(payload: never) => void>>();

  reset() {
    this.snapshot = createMockSnapshot();
    this.listeners.clear();
  }

  private emit<K extends EventName>(event: K, payload: AppEventMap[K]) {
    this.listeners.get(event)?.forEach((handler) => handler(payload as never));
  }

  emitSubtitle(subtitle: SubtitleUpdate) {
    this.snapshot.subtitle = structuredClone(subtitle);
    this.emit("subtitle-update", structuredClone(subtitle));
  }

  async getAppSnapshot() {
    return structuredClone(this.snapshot);
  }

  async listAudioInputDevices() {
    return structuredClone(mockAudioInputDevices);
  }

  async listAudioOutputDevices() {
    return structuredClone(mockAudioOutputDevices);
  }

  async saveSettings(settings: AppSettings) {
    this.snapshot.settings = structuredClone(settings);
  }

  async applySettings(settings: AppSettings) {
    this.snapshot.settings = structuredClone(settings);
    this.snapshot.runtime = {
      ...this.snapshot.runtime,
      activeSpeechBackend: settings.speech.backend,
      activeTranslationBackend: settings.translation.enabled ? settings.translation.backend : "disabled",
    };
    this.emit("app-snapshot", structuredClone(this.snapshot));
    return this.getAppSnapshot();
  }

  async startSession() {
    this.snapshot.runtime = {
      phase: "running",
      isRunning: true,
      generationId: this.snapshot.runtime.generationId + 1,
      activeSpeechBackend: this.snapshot.settings.speech.backend,
      activeTranslationBackend: this.snapshot.settings.translation.enabled
        ? this.snapshot.settings.translation.backend
        : "disabled",
      sttRtf: 0.31,
      translationMs: 218,
      queueDepth: 0,
      error: null,
    };
    this.emit("runtime-status", { ...this.snapshot.runtime });
    return { ...this.snapshot.runtime };
  }

  async stopSession() {
    this.snapshot.runtime = {
      ...idleRuntime,
      generationId: this.snapshot.runtime.generationId,
      activeSpeechBackend: this.snapshot.settings.speech.backend,
      activeTranslationBackend: this.snapshot.settings.translation.enabled
        ? this.snapshot.settings.translation.backend
        : "disabled",
    };
    this.emit("runtime-status", { ...this.snapshot.runtime });
    return { ...this.snapshot.runtime };
  }

  async setOverlayState(state: { locked?: boolean; visible?: boolean }) {
    this.snapshot.settings.overlay = { ...this.snapshot.settings.overlay, ...state };
    this.emit("app-snapshot", structuredClone(this.snapshot));
  }

  async runBenchmark(settings: AppSettings) {
    const usesRealSpeech = settings.speech.backend !== "mock";
    const usesRealTranslation = settings.translation.enabled
      && settings.translation.backend !== "mock"
      && settings.translation.backend !== "disabled";
    if (usesRealSpeech || usesRealTranslation) {
      throw {
        code: "benchmark_audio_sample_required",
        message: "実バックエンドのベンチマークには内容が既知の音声サンプルが必要です。現在の構成テストはモック専用です",
        issues: [],
      };
    }
    const isQuality = settings.speech.model.includes("large");
    return {
      speechBackend: settings.speech.backend,
      translationBackend: settings.translation.enabled ? settings.translation.backend : "disabled",
      sttRtf: isQuality ? 0.48 : 0.26,
      translationMs: settings.translation.enabled ? 214 : 0,
      totalMs: isQuality ? 1720 : 1260,
      simulated: true,
      rating: "mock_only",
    } satisfies BenchmarkResult;
  }

  async injectDemoSubtitle() {
    this.snapshot.subtitle = {
      ...demoSubtitle,
      generationId: this.snapshot.runtime.generationId,
      sequence: this.snapshot.subtitle.sequence + 1,
    };
    this.emit("subtitle-update", { ...this.snapshot.subtitle });
  }

  async listen<K extends EventName>(event: K, handler: (payload: AppEventMap[K]) => void) {
    const handlers = this.listeners.get(event) ?? new Set();
    handlers.add(handler as (payload: never) => void);
    this.listeners.set(event, handlers);
    return () => handlers.delete(handler as (payload: never) => void);
  }
}

class TauriTransport implements AppTransport {
  private async invoke<T>(command: string, args?: Record<string, unknown>) {
    const { invoke } = await import("@tauri-apps/api/core");
    return invoke<T>(command, args);
  }

  getAppSnapshot() { return this.invoke<AppSnapshot>("get_app_snapshot"); }
  listAudioInputDevices() { return this.invoke<AudioDeviceInfo[]>("list_audio_input_devices"); }
  listAudioOutputDevices() { return this.invoke<AudioDeviceInfo[]>("list_audio_output_devices"); }
  saveSettings(settings: AppSettings) { return this.invoke<void>("save_settings", { settings }); }
  applySettings(settings: AppSettings) { return this.invoke<AppSnapshot>("apply_settings", { settings }); }
  startSession() { return this.invoke<RuntimeStatus>("start_session"); }
  stopSession() { return this.invoke<RuntimeStatus>("stop_session"); }
  setOverlayState(state: { locked?: boolean; visible?: boolean }) { return this.invoke<void>("set_overlay_state", state); }
  runBenchmark(settings: AppSettings) { return this.invoke<BenchmarkResult>("run_benchmark", { settings }); }
  injectDemoSubtitle() { return this.invoke<void>("inject_demo_subtitle"); }

  async listen<K extends EventName>(event: K, handler: (payload: AppEventMap[K]) => void) {
    const { listen } = await import("@tauri-apps/api/event");
    return listen<AppEventMap[K]>(event, ({ payload }) => handler(payload));
  }
}

const mockTransport = new MockTransport();

function isTauriRuntime() {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function getTransport(): AppTransport {
  return isTauriRuntime() ? new TauriTransport() : mockTransport;
}

export function resetMockTransport() {
  mockTransport.reset();
}

export function emitMockSubtitle(subtitle: SubtitleUpdate) {
  mockTransport.emitSubtitle(subtitle);
}
