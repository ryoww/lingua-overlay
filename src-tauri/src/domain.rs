use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Auto,
    M1Balanced,
    IntelNpuBalanced,
    IntelGpuBalanced,
    RtxQuality,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechBackend {
    Mock,
    WhisperCppCpu,
    WhisperCppMetal,
    WhisperCppCuda,
    OpenvinoNpu,
    OpenvinoGpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationBackend {
    Disabled,
    Mock,
    Ctranslate2Cpu,
    Ctranslate2Cuda,
}

pub const NLLB_TRANSLATION_MODEL: &str = "nllb-200-distilled-600m";
pub const OPUS_MT_JA_EN_TRANSLATION_MODEL: &str = "opus-mt-ja-en";
pub const QUICKMT_JA_EN_TRANSLATION_MODEL: &str = "quickmt-ja-en";

pub fn is_supported_translation_model(model: &str) -> bool {
    matches!(
        model,
        NLLB_TRANSLATION_MODEL | QUICKMT_JA_EN_TRANSLATION_MODEL
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSource {
    Microphone,
    System,
    Mixed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationTiming {
    UtteranceEnd,
}

impl<'de> Deserialize<'de> for TranslationTiming {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        match value.as_str() {
            "utterance_end" | "clause" | "sentence" | "manual" => Ok(Self::UtteranceEnd),
            _ => Err(serde::de::Error::unknown_variant(
                &value,
                &["utterance_end"],
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubtitlePosition {
    TopCenter,
    BottomCenter,
    BottomLeft,
    BottomRight,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimePhase {
    Idle,
    Loading,
    Running,
    Stopping,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DetectedLanguage {
    Japanese,
    NonJapanese {
        #[serde(skip_serializing_if = "Option::is_none", default)]
        code: Option<String>,
    },
    Unknown,
}

impl DetectedLanguage {
    pub fn non_japanese(code: impl Into<String>) -> Self {
        Self::NonJapanese {
            code: Some(code.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSettings {
    pub backend: SpeechBackend,
    pub model: String,
    pub model_path: String,
    pub device: String,
    pub compute_type: String,
    pub beam_size: u16,
    pub threads: Option<u16>,
}

impl Default for SpeechSettings {
    fn default() -> Self {
        Self {
            backend: SpeechBackend::Mock,
            model: "whisper-small".into(),
            model_path: "./model/whisper/ggml-small-q5_1.bin".into(),
            device: "auto".into(),
            compute_type: "q5_1".into(),
            beam_size: 1,
            threads: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranslationSettings {
    pub enabled: bool,
    pub backend: TranslationBackend,
    pub model: String,
    pub model_path: String,
    pub device: String,
    pub compute_type: String,
    pub beam_size: u16,
}

impl Default for TranslationSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: TranslationBackend::Mock,
            model: NLLB_TRANSLATION_MODEL.into(),
            model_path: "./model/nllb-200-distilled-600M-ct2".into(),
            device: "auto".into(),
            compute_type: "int8".into(),
            beam_size: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VadSettings {
    pub enabled: bool,
    pub threshold: f32,
    pub silence_ms: u32,
}

impl Default for VadSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.55,
            silence_ms: 500,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioSettings {
    pub source: AudioSource,
    pub device_id: Option<String>,
    pub vad: VadSettings,
    pub chunk_ms: u32,
    pub overlap_ms: u32,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            source: AudioSource::Microphone,
            device_id: None,
            vad: VadSettings::default(),
            chunk_ms: 1_000,
            overlap_ms: 300,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleSettings {
    pub show_partial: bool,
    pub timing: TranslationTiming,
    pub hold_ms: u32,
    pub source_lines: u8,
    pub translation_lines: u8,
    pub opacity: f32,
    pub font_scale: f32,
    pub position: SubtitlePosition,
}

impl Default for SubtitleSettings {
    fn default() -> Self {
        Self {
            show_partial: true,
            timing: TranslationTiming::UtteranceEnd,
            hold_ms: 4_000,
            source_lines: 2,
            translation_lines: 2,
            opacity: 0.58,
            font_scale: 1.0,
            position: SubtitlePosition::BottomCenter,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlaySettings {
    pub locked: bool,
    pub visible: bool,
}

impl Default for OverlaySettings {
    fn default() -> Self {
        Self {
            locked: true,
            visible: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    pub preset: Preset,
    pub speech: SpeechSettings,
    pub translation: TranslationSettings,
    pub audio: AudioSettings,
    pub subtitle: SubtitleSettings,
    pub overlay: OverlaySettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            preset: Preset::Auto,
            speech: SpeechSettings::default(),
            translation: TranslationSettings::default(),
            audio: AudioSettings::default(),
            subtitle: SubtitleSettings::default(),
            overlay: OverlaySettings::default(),
        }
    }
}

impl AppSettings {
    pub fn active_translation_backend(&self) -> TranslationBackend {
        if self.translation.enabled {
            self.translation.backend
        } else {
            TranslationBackend::Disabled
        }
    }

    #[allow(dead_code)]
    pub fn for_preset(preset: Preset) -> Self {
        let mut settings = Self {
            preset,
            ..Self::default()
        };

        match preset {
            Preset::Auto => {}
            Preset::M1Balanced => {
                settings.speech.backend = SpeechBackend::WhisperCppMetal;
                settings.speech.device = "metal".into();
                settings.translation.backend = TranslationBackend::Ctranslate2Cpu;
                settings.translation.device = "cpu".into();
            }
            Preset::IntelNpuBalanced => {
                settings.speech.backend = SpeechBackend::OpenvinoNpu;
                settings.speech.model_path = "./model/whisper-small-openvino".into();
                settings.speech.device = "npu".into();
                settings.speech.compute_type = "int8".into();
                settings.translation.backend = TranslationBackend::Ctranslate2Cpu;
                settings.translation.device = "cpu".into();
                // Intel CPUのNLLB 600Mは字幕には遅いため、既定は日英専用のQuickMT。
                settings.translation.model = QUICKMT_JA_EN_TRANSLATION_MODEL.into();
                settings.translation.model_path = "./model/quickmt-ja-en-ct2".into();
            }
            Preset::IntelGpuBalanced => {
                settings.speech.backend = SpeechBackend::OpenvinoGpu;
                settings.speech.model_path = "./model/whisper-small-openvino".into();
                settings.speech.device = "gpu".into();
                settings.speech.compute_type = "int8".into();
                settings.translation.backend = TranslationBackend::Ctranslate2Cpu;
                settings.translation.device = "cpu".into();
                settings.translation.model = QUICKMT_JA_EN_TRANSLATION_MODEL.into();
                settings.translation.model_path = "./model/quickmt-ja-en-ct2".into();
            }
            Preset::RtxQuality => {
                settings.speech.backend = SpeechBackend::WhisperCppCuda;
                settings.speech.model = "whisper-large-v3-turbo".into();
                settings.speech.model_path = "./model/whisper/ggml-large-v3-turbo.bin".into();
                settings.speech.device = "cuda:0".into();
                settings.speech.compute_type = "float16".into();
                settings.translation.backend = TranslationBackend::Ctranslate2Cuda;
                settings.translation.device = "cuda:0".into();
                settings.translation.compute_type = "float16".into();
            }
            Preset::Custom => {}
        }

        settings
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProfile {
    pub name: String,
    pub vendor: String,
    pub dedicated_memory_mb: Option<u64>,
    pub supports_cuda: bool,
    pub supports_metal: bool,
    pub supports_openvino: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NpuProfile {
    pub name: String,
    pub vendor: String,
    pub supports_openvino: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareProfile {
    pub os: String,
    pub architecture: String,
    pub cpu_name: String,
    pub logical_cores: usize,
    pub total_memory_mb: u64,
    pub available_memory_mb: u64,
    pub is_on_battery: Option<bool>,
    pub gpus: Vec<GpuProfile>,
    pub npus: Vec<NpuProfile>,
    pub detection_warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendCapability<T> {
    pub backend: T,
    pub available: bool,
    pub implemented: bool,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapabilityMatrix {
    pub speech_backends: Vec<BackendCapability<SpeechBackend>>,
    pub translation_backends: Vec<BackendCapability<TranslationBackend>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    pub phase: RuntimePhase,
    pub is_running: bool,
    pub generation_id: u64,
    pub active_speech_backend: SpeechBackend,
    pub active_translation_backend: TranslationBackend,
    pub stt_rtf: Option<f64>,
    pub translation_ms: Option<u64>,
    pub queue_depth: usize,
    pub error: Option<String>,
}

impl RuntimeStatus {
    pub fn idle(settings: &AppSettings, generation_id: u64) -> Self {
        Self {
            phase: RuntimePhase::Idle,
            is_running: false,
            generation_id,
            active_speech_backend: settings.speech.backend,
            active_translation_backend: settings.active_translation_backend(),
            stt_rtf: None,
            translation_ms: None,
            queue_depth: 0,
            error: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleState {
    pub committed_source: String,
    pub unstable_source: String,
    pub committed_translation: String,
    pub detected_language: DetectedLanguage,
    pub is_speaking: bool,
    pub generation_id: u64,
    pub sequence: u64,
}

impl Default for SubtitleState {
    fn default() -> Self {
        Self {
            committed_source: String::new(),
            unstable_source: String::new(),
            committed_translation: String::new(),
            detected_language: DetectedLanguage::Unknown,
            is_speaking: false,
            generation_id: 0,
            sequence: 0,
        }
    }
}

impl DetectedLanguage {
    pub fn is_japanese(&self) -> bool {
        matches!(self, DetectedLanguage::Japanese)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSnapshot {
    pub settings: AppSettings,
    pub hardware: HardwareProfile,
    pub capabilities: CapabilityMatrix,
    pub runtime: RuntimeStatus,
    pub subtitle: SubtitleState,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkResult {
    pub speech_backend: SpeechBackend,
    pub translation_backend: TranslationBackend,
    pub stt_rtf: f64,
    pub translation_ms: u64,
    pub total_ms: u64,
    pub simulated: bool,
    pub rating: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidationIssue {
    pub field: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CommandError {
    pub code: String,
    pub message: String,
    pub issues: Vec<ValidationIssue>,
}

impl CommandError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            issues: Vec::new(),
        }
    }

    pub fn validation(issues: Vec<ValidationIssue>) -> Self {
        Self {
            code: "validation_failed".into(),
            message: "設定を適用できませんでした".into(),
            issues,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_contract_uses_camel_case_fields_and_snake_case_enums() {
        let value = serde_json::to_value(AppSettings::default()).unwrap();

        assert_eq!(value["preset"], "auto");
        assert_eq!(value["speech"]["backend"], "mock");
        assert_eq!(
            value["speech"]["modelPath"],
            "./model/whisper/ggml-small-q5_1.bin"
        );
        assert!(value["speech"].get("model_path").is_none());
        assert_eq!(value["subtitle"]["timing"], "utterance_end");
    }

    #[test]
    fn legacy_translation_timings_normalize_to_utterance_end() {
        for legacy in ["clause", "sentence", "manual"] {
            let timing: TranslationTiming =
                serde_json::from_value(serde_json::Value::String(legacy.into())).unwrap();
            assert_eq!(timing, TranslationTiming::UtteranceEnd);
            assert_eq!(serde_json::to_value(timing).unwrap(), "utterance_end");
        }
    }

    #[test]
    fn disabled_translation_reports_disabled_as_the_active_backend() {
        let mut settings = AppSettings::default();
        settings.translation.enabled = false;

        assert_eq!(
            settings.active_translation_backend(),
            TranslationBackend::Disabled
        );
        assert_eq!(
            RuntimeStatus::idle(&settings, 1).active_translation_backend,
            TranslationBackend::Disabled
        );
    }
}
