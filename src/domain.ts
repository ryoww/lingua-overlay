export type PresetId =
  | "auto"
  | "m1_balanced"
  | "intel_npu_balanced"
  | "intel_gpu_balanced"
  | "rtx_quality"
  | "custom";

export type SpeechBackend =
  | "mock"
  | "whisper_cpp_cpu"
  | "whisper_cpp_metal"
  | "whisper_cpp_cuda"
  | "openvino_npu"
  | "openvino_gpu";

export type TranslationBackend =
  | "disabled"
  | "mock"
  | "ctranslate2_cpu"
  | "ctranslate2_cuda";

export type AudioSource = "microphone" | "system" | "mixed";
export type TranslationTiming = "utterance_end";
export type SubtitlePosition = "top_center" | "bottom_center" | "bottom_left" | "bottom_right" | "custom";
export type RuntimePhase = "idle" | "loading" | "running" | "stopping" | "error";
export type DetectedLanguage =
  | { kind: "japanese" }
  | { kind: "non_japanese"; code?: string }
  | { kind: "unknown" };

export const DETECTED_JAPANESE: DetectedLanguage = { kind: "japanese" };
export const DETECTED_UNKNOWN: DetectedLanguage = { kind: "unknown" };
export function detectedNonJapanese(code?: string): DetectedLanguage {
  return code === undefined ? { kind: "non_japanese" } : { kind: "non_japanese", code };
}

export interface SpeechSettings {
  backend: SpeechBackend;
  model: string;
  modelPath: string;
  device: string;
  computeType: string;
  beamSize: number;
  threads: number | null;
}

export interface TranslationSettings {
  enabled: boolean;
  backend: TranslationBackend;
  model: string;
  modelPath: string;
  device: string;
  computeType: string;
  beamSize: number;
}

export interface VadSettings {
  enabled: boolean;
  threshold: number;
  silenceMs: number;
}

export interface AudioSettings {
  source: AudioSource;
  deviceId: string | null;
  vad: VadSettings;
  chunkMs: number;
  overlapMs: number;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  isDefault: boolean;
}

export interface SubtitleSettings {
  showPartial: boolean;
  timing: TranslationTiming;
  holdMs: number;
  sourceLines: number;
  translationLines: number;
  opacity: number;
  fontScale: number;
  position: SubtitlePosition;
}

export interface OverlaySettings {
  locked: boolean;
  visible: boolean;
}

export interface AppSettings {
  preset: PresetId;
  speech: SpeechSettings;
  translation: TranslationSettings;
  audio: AudioSettings;
  subtitle: SubtitleSettings;
  overlay: OverlaySettings;
}

export interface GpuProfile {
  name: string;
  vendor: string;
  dedicatedMemoryMb: number | null;
  supportsCuda: boolean;
  supportsMetal: boolean;
  supportsOpenvino: boolean;
}

export interface NpuProfile {
  name: string;
  vendor: string;
  supportsOpenvino: boolean;
}

export interface HardwareProfile {
  os: string;
  architecture: string;
  cpuName: string;
  logicalCores: number;
  totalMemoryMb: number;
  availableMemoryMb: number;
  isOnBattery: boolean | null;
  gpus: GpuProfile[];
  npus: NpuProfile[];
  detectionWarnings: string[];
}

export interface BackendCapability<T> {
  backend: T;
  available: boolean;
  implemented: boolean;
  reason: string | null;
}

export interface CapabilityMatrix {
  speechBackends: BackendCapability<SpeechBackend>[];
  translationBackends: BackendCapability<TranslationBackend>[];
}

export interface RuntimeStatus {
  phase: RuntimePhase;
  isRunning: boolean;
  generationId: number;
  activeSpeechBackend: SpeechBackend;
  activeTranslationBackend: TranslationBackend;
  sttRtf: number | null;
  translationMs: number | null;
  queueDepth: number;
  error: string | null;
}

export interface SubtitleUpdate {
  committedSource: string;
  unstableSource: string;
  committedTranslation: string;
  detectedLanguage: DetectedLanguage;
  isSpeaking: boolean;
  generationId: number;
  sequence: number;
}

export interface AppSnapshot {
  settings: AppSettings;
  hardware: HardwareProfile;
  capabilities: CapabilityMatrix;
  runtime: RuntimeStatus;
  subtitle: SubtitleUpdate;
}

export interface BenchmarkResult {
  speechBackend: SpeechBackend;
  translationBackend: TranslationBackend;
  sttRtf: number;
  translationMs: number;
  totalMs: number;
  simulated: boolean;
  rating: string;
}

export interface ValidationIssue {
  field: string;
  message: string;
}

export interface CommandError {
  code: string;
  message: string;
  issues: ValidationIssue[];
}

export interface ParsedCommandError {
  message: string;
  issues: ValidationIssue[];
}

export type AppEventMap = {
  "runtime-status": RuntimeStatus;
  "subtitle-update": SubtitleUpdate;
  "app-snapshot": AppSnapshot;
};

export const SPEECH_MODELS = ["whisper-small", "whisper-medium", "whisper-large-v3-turbo", "whisper-large-v3"] as const;
export const TRANSLATION_MODELS = ["nllb-200-distilled-600m", "quickmt-ja-en"] as const;
export const DEVICES = ["auto", "cpu", "metal", "npu", "gpu", "cuda:0"] as const;
export const COMPUTE_TYPES = ["int8", "q5_1", "float16", "float32"] as const;

function whisperModelSlug(model: string) {
  return model.replace(/^whisper-/, "").replaceAll("_", "-");
}

function whisperQuantSlug(computeType: string) {
  const slugs: Record<string, string | null> = {
    int8: "q8_0",
    q5_1: "q5_1",
    float16: null,
    float32: null,
  };
  return computeType in slugs ? slugs[computeType] : computeType.replaceAll("_", "-");
}

function speechModelPath(settings: SpeechSettings) {
  if (settings.backend === "mock") return "./model/mock/whisper";
  if (settings.backend === "openvino_npu" || settings.backend === "openvino_gpu") {
    return `./model/whisper-${whisperModelSlug(settings.model)}-openvino`;
  }
  const quant = whisperQuantSlug(settings.computeType);
  return `./model/whisper/ggml-${whisperModelSlug(settings.model)}${quant ? `-${quant}` : ""}.bin`;
}

export function normalizeSpeechSettings(current: SpeechSettings, patch: Partial<SpeechSettings>): SpeechSettings {
  const backendChanged = patch.backend !== undefined && patch.backend !== current.backend;
  const next = { ...current, ...patch };

  if (backendChanged) {
    if (next.backend === "mock") Object.assign(next, { device: "auto", computeType: "q5_1" });
    if (next.backend === "whisper_cpp_cpu") Object.assign(next, { device: "cpu", computeType: "q5_1" });
    if (next.backend === "whisper_cpp_metal") Object.assign(next, { device: "metal", computeType: "q5_1" });
    if (next.backend === "whisper_cpp_cuda") Object.assign(next, { device: "cuda:0", computeType: "float16" });
    if (next.backend === "openvino_npu") Object.assign(next, { device: "npu", computeType: "int8" });
    if (next.backend === "openvino_gpu") Object.assign(next, { device: "gpu", computeType: "int8" });
  }

  if ((next.backend === "openvino_npu" || next.backend === "openvino_gpu") && next.computeType !== "int8") {
    next.computeType = "int8";
  }
  next.modelPath = speechModelPath(next);
  return next;
}

function translationModelPath(model: string) {
  if (model === "nllb-200-distilled-600m") return "./model/nllb-200-distilled-600M-ct2";
  if (model === "quickmt-ja-en") return "./model/quickmt-ja-en-ct2";
  return "";
}

function parseJsonObject(value: string): unknown {
  try {
    return JSON.parse(value);
  } catch {
    return null;
  }
}

function commandErrorCandidate(error: unknown): unknown {
  if (error instanceof Error) return parseJsonObject(error.message) ?? { message: error.message };
  if (typeof error === "string") return parseJsonObject(error) ?? { message: error };
  return error;
}

export function parseCommandError(error: unknown): ParsedCommandError {
  const candidate = commandErrorCandidate(error);
  if (typeof candidate !== "object" || candidate === null) {
    return { message: "処理に失敗しました", issues: [] };
  }

  const value = candidate as Partial<CommandError>;
  const issues = Array.isArray(value.issues)
    ? value.issues.filter((issue): issue is ValidationIssue =>
        typeof issue === "object"
        && issue !== null
        && typeof issue.field === "string"
        && typeof issue.message === "string")
    : [];
  return {
    message: typeof value.message === "string" && value.message.length > 0 ? value.message : "処理に失敗しました",
    issues,
  };
}

export function normalizeTranslationSettings(
  current: TranslationSettings,
  patch: Partial<TranslationSettings>,
): TranslationSettings {
  const backendChanged = patch.backend !== undefined && patch.backend !== current.backend;
  const next = { ...current, ...patch };

  if (!TRANSLATION_MODELS.includes(next.model as (typeof TRANSLATION_MODELS)[number])) {
    next.model = "nllb-200-distilled-600m";
  }

  if (backendChanged) {
    if (next.backend === "disabled") Object.assign(next, { enabled: false, device: "cpu", computeType: "int8" });
    if (next.backend === "mock") Object.assign(next, { enabled: true, device: "auto", computeType: "int8" });
    if (next.backend === "ctranslate2_cpu") Object.assign(next, { enabled: true, device: "cpu", computeType: "int8" });
    if (next.backend === "ctranslate2_cuda") Object.assign(next, { enabled: true, device: "cuda:0", computeType: "float16" });
  }

  if (patch.enabled === true && next.backend === "disabled") {
    Object.assign(next, { backend: "mock", enabled: true, device: "auto", computeType: "int8" });
  }

  if (next.backend === "ctranslate2_cpu" && !["int8", "float32"].includes(next.computeType)) {
    next.computeType = "int8";
  }
  if (next.backend === "ctranslate2_cuda" && !["float16", "int8"].includes(next.computeType)) {
    next.computeType = "float16";
  }
  next.modelPath = next.backend === "disabled" ? "" : translationModelPath(next.model);
  return next;
}

export const DEFAULT_SETTINGS: AppSettings = {
  preset: "auto",
  speech: {
    backend: "mock",
    model: "whisper-small",
    modelPath: "./model/whisper/ggml-small-q5_1.bin",
    device: "auto",
    computeType: "q5_1",
    beamSize: 1,
    threads: null,
  },
  translation: {
    enabled: true,
    backend: "mock",
    model: "nllb-200-distilled-600m",
    modelPath: "./model/nllb-200-distilled-600M-ct2",
    device: "auto",
    computeType: "int8",
    beamSize: 1,
  },
  audio: {
    source: "microphone",
    deviceId: null,
    vad: { enabled: true, threshold: 0.55, silenceMs: 500 },
    chunkMs: 1000,
    overlapMs: 300,
  },
  subtitle: {
    showPartial: true,
    timing: "utterance_end",
    holdMs: 4000,
    sourceLines: 2,
    translationLines: 2,
    opacity: 0.58,
    fontScale: 1,
    position: "bottom_center",
  },
  overlay: { locked: true, visible: true },
};

export const PRESET_SETTINGS: Record<Exclude<PresetId, "custom">, AppSettings> = {
  auto: structuredClone(DEFAULT_SETTINGS),
  m1_balanced: {
    ...structuredClone(DEFAULT_SETTINGS),
    preset: "m1_balanced",
    speech: { ...DEFAULT_SETTINGS.speech, backend: "whisper_cpp_metal", device: "metal" },
    translation: { ...DEFAULT_SETTINGS.translation, backend: "ctranslate2_cpu", device: "cpu" },
  },
  intel_npu_balanced: {
    ...structuredClone(DEFAULT_SETTINGS),
    preset: "intel_npu_balanced",
    speech: {
      ...DEFAULT_SETTINGS.speech,
      backend: "openvino_npu",
      device: "npu",
      computeType: "int8",
      modelPath: "./model/whisper-small-openvino",
    },
    // Intel CPUのNLLB 600Mは字幕には遅い（日→英 653 ms）ため、既定は日英専用のQuickMT（98 ms）。
    translation: {
      ...DEFAULT_SETTINGS.translation,
      backend: "ctranslate2_cpu",
      device: "cpu",
      model: "quickmt-ja-en",
      modelPath: "./model/quickmt-ja-en-ct2",
    },
  },
  intel_gpu_balanced: {
    ...structuredClone(DEFAULT_SETTINGS),
    preset: "intel_gpu_balanced",
    speech: {
      ...DEFAULT_SETTINGS.speech,
      backend: "openvino_gpu",
      device: "gpu",
      computeType: "int8",
      modelPath: "./model/whisper-small-openvino",
    },
    translation: {
      ...DEFAULT_SETTINGS.translation,
      backend: "ctranslate2_cpu",
      device: "cpu",
      model: "quickmt-ja-en",
      modelPath: "./model/quickmt-ja-en-ct2",
    },
  },
  rtx_quality: {
    ...structuredClone(DEFAULT_SETTINGS),
    preset: "rtx_quality",
    speech: {
      ...DEFAULT_SETTINGS.speech,
      backend: "whisper_cpp_cuda",
      model: "whisper-large-v3-turbo",
      modelPath: "./model/whisper/ggml-large-v3-turbo.bin",
      device: "cuda:0",
      computeType: "float16",
    },
    translation: { ...DEFAULT_SETTINGS.translation, backend: "ctranslate2_cuda", device: "cuda:0", computeType: "float16" },
  },
};
