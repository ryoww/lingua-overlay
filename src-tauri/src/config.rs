use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::domain::{
    AppSettings, AudioSource, CapabilityMatrix, SpeechBackend, TranslationBackend, ValidationIssue,
    is_supported_translation_model,
};

#[derive(Debug, Clone)]
pub struct ConfigStore {
    path: PathBuf,
}

impl ConfigStore {
    pub fn new(config_dir: impl Into<PathBuf>) -> Self {
        Self {
            path: config_dir.into().join("settings.json"),
        }
    }

    #[cfg(test)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<AppSettings, String> {
        if !self.path.exists() {
            return Ok(AppSettings::default());
        }
        let bytes = fs::read(&self.path)
            .map_err(|error| format!("設定ファイルを読み込めませんでした: {error}"))?;
        let mut settings: AppSettings = serde_json::from_slice(&bytes)
            .map_err(|error| format!("設定ファイルを解析できませんでした: {error}"))?;
        migrate_unsupported_translation_model(&mut settings);
        Ok(settings)
    }

    pub fn save(&self, settings: &AppSettings) -> Result<(), String> {
        let parent = self
            .path
            .parent()
            .ok_or_else(|| "設定ファイルの保存先が不正です".to_owned())?;
        fs::create_dir_all(parent)
            .map_err(|error| format!("設定ディレクトリを作成できませんでした: {error}"))?;

        let payload = serde_json::to_vec_pretty(settings)
            .map_err(|error| format!("設定をJSONへ変換できませんでした: {error}"))?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temp_path =
            self.path
                .with_extension(format!("json.{}.{}.tmp", std::process::id(), nonce));

        let write_result = (|| -> Result<(), String> {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp_path)
                .map_err(|error| format!("一時設定ファイルを作成できませんでした: {error}"))?;
            file.write_all(&payload)
                .map_err(|error| format!("一時設定ファイルへ書き込めませんでした: {error}"))?;
            file.sync_all()
                .map_err(|error| format!("一時設定ファイルを同期できませんでした: {error}"))?;
            atomic_replace(&temp_path, &self.path)?;
            sync_parent(parent);
            Ok(())
        })();

        if write_result.is_err() {
            let _ = fs::remove_file(&temp_path);
        }
        write_result
    }
}

fn migrate_unsupported_translation_model(settings: &mut AppSettings) {
    if !is_supported_translation_model(&settings.translation.model) {
        settings.translation.model = "nllb-200-distilled-600m".into();
        settings.translation.model_path = "./model/nllb-200-distilled-600M-ct2".into();
    }
}

pub fn validate_settings(
    settings: &AppSettings,
    capabilities: &CapabilityMatrix,
    require_implemented: bool,
) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();

    if settings.speech.model.trim().is_empty() {
        issue(&mut issues, "speech.model", "モデル名は空にできません");
    }
    if settings.speech.model_path.trim().is_empty() {
        issue(
            &mut issues,
            "speech.modelPath",
            "モデルパスは空にできません",
        );
    }
    if !(1..=16).contains(&settings.speech.beam_size) {
        issue(
            &mut issues,
            "speech.beamSize",
            "beam sizeは1から16の範囲で指定してください",
        );
    }
    if settings.speech.threads == Some(0) {
        issue(
            &mut issues,
            "speech.threads",
            "スレッド数は1以上、または自動を指定してください",
        );
    }
    validate_speech_device(
        settings.speech.backend,
        &settings.speech.device,
        &mut issues,
    );
    validate_speech_compute_type(
        settings.speech.backend,
        &settings.speech.compute_type,
        &mut issues,
    );

    if settings.translation.enabled {
        if settings.translation.backend == TranslationBackend::Disabled {
            issue(
                &mut issues,
                "translation.backend",
                "翻訳が有効な場合はdisabled以外を選択してください",
            );
        }
        if settings.translation.model.trim().is_empty() {
            issue(
                &mut issues,
                "translation.model",
                "翻訳モデル名は空にできません",
            );
        }
        if !is_supported_translation_model(&settings.translation.model) {
            issue(
                &mut issues,
                "translation.model",
                "選択した翻訳モデルは対応していません",
            );
        }
        if settings.translation.model_path.trim().is_empty() {
            issue(
                &mut issues,
                "translation.modelPath",
                "翻訳モデルパスは空にできません",
            );
        }
        if !(1..=16).contains(&settings.translation.beam_size) {
            issue(
                &mut issues,
                "translation.beamSize",
                "beam sizeは1から16の範囲で指定してください",
            );
        }
        validate_translation_device(
            settings.translation.backend,
            &settings.translation.device,
            &mut issues,
        );
        validate_translation_compute_type(
            settings.translation.backend,
            &settings.translation.compute_type,
            &mut issues,
        );
    }

    if !(0.0..=1.0).contains(&settings.audio.vad.threshold) {
        issue(
            &mut issues,
            "audio.vad.threshold",
            "VADしきい値は0から1の範囲で指定してください",
        );
    }
    if settings.audio.vad.silence_ms < 100 || settings.audio.vad.silence_ms > 5_000 {
        issue(
            &mut issues,
            "audio.vad.silenceMs",
            "無音判定は100msから5000msの範囲で指定してください",
        );
    }
    if settings.audio.chunk_ms < 200 || settings.audio.chunk_ms > 10_000 {
        issue(
            &mut issues,
            "audio.chunkMs",
            "チャンク長は200msから10000msの範囲で指定してください",
        );
    }
    if settings.audio.overlap_ms >= settings.audio.chunk_ms {
        issue(
            &mut issues,
            "audio.overlapMs",
            "オーバーラップはチャンク長より短くしてください",
        );
    }
    if require_implemented && settings.audio.source == AudioSource::Mixed {
        issue(
            &mut issues,
            "audio.source",
            "マイクとシステム音声の混合入力はまだ実装されていません",
        );
    }
    if !(500..=60_000).contains(&settings.subtitle.hold_ms) {
        issue(
            &mut issues,
            "subtitle.holdMs",
            "字幕保持時間は500msから60000msの範囲で指定してください",
        );
    }
    if !(1..=8).contains(&settings.subtitle.source_lines) {
        issue(
            &mut issues,
            "subtitle.sourceLines",
            "原文行数は1から8の範囲で指定してください",
        );
    }
    if !(1..=8).contains(&settings.subtitle.translation_lines) {
        issue(
            &mut issues,
            "subtitle.translationLines",
            "翻訳行数は1から8の範囲で指定してください",
        );
    }
    if !(0.2..=1.0).contains(&settings.subtitle.opacity) {
        issue(
            &mut issues,
            "subtitle.opacity",
            "背景不透明度は0.2から1の範囲で指定してください",
        );
    }
    if !(0.5..=3.0).contains(&settings.subtitle.font_scale) {
        issue(
            &mut issues,
            "subtitle.fontScale",
            "文字倍率は0.5から3の範囲で指定してください",
        );
    }

    validate_speech_capability(
        settings.speech.backend,
        capabilities,
        require_implemented,
        &mut issues,
    );
    if settings.translation.enabled {
        validate_translation_capability(
            settings.translation.backend,
            capabilities,
            require_implemented,
            &mut issues,
        );
    }

    issues
}

fn validate_speech_device(backend: SpeechBackend, actual: &str, issues: &mut Vec<ValidationIssue>) {
    let expected = match backend {
        SpeechBackend::Mock => "auto",
        SpeechBackend::WhisperCppCpu => "cpu",
        SpeechBackend::WhisperCppMetal => "metal",
        SpeechBackend::WhisperCppCuda => "cuda:0",
        SpeechBackend::OpenvinoNpu => "npu",
        SpeechBackend::OpenvinoGpu => "gpu",
    };
    if actual != expected {
        issue(
            issues,
            "speech.device",
            &format!("選択したバックエンドのデバイスは{expected}です"),
        );
    }
}

fn validate_translation_device(
    backend: TranslationBackend,
    actual: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let expected = match backend {
        TranslationBackend::Disabled => return,
        TranslationBackend::Mock => "auto",
        TranslationBackend::Ctranslate2Cpu => "cpu",
        TranslationBackend::Ctranslate2Cuda => "cuda:0",
    };
    if actual != expected {
        issue(
            issues,
            "translation.device",
            &format!("選択したバックエンドのデバイスは{expected}です"),
        );
    }
}

fn validate_speech_compute_type(
    backend: SpeechBackend,
    actual: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let valid = match backend {
        SpeechBackend::Mock => actual == "q5_1",
        SpeechBackend::OpenvinoNpu | SpeechBackend::OpenvinoGpu => {
            matches!(actual, "int8" | "float16" | "float32")
        }
        SpeechBackend::WhisperCppCpu
        | SpeechBackend::WhisperCppMetal
        | SpeechBackend::WhisperCppCuda => matches!(actual, "q5_1" | "int8" | "float16"),
    };
    if !valid {
        issue(
            issues,
            "speech.computeType",
            "選択したバックエンドではこの演算精度を利用できません",
        );
    }
}

fn validate_translation_compute_type(
    backend: TranslationBackend,
    actual: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let valid = match backend {
        TranslationBackend::Disabled => true,
        TranslationBackend::Mock => actual == "int8",
        TranslationBackend::Ctranslate2Cpu => matches!(actual, "int8" | "float32"),
        TranslationBackend::Ctranslate2Cuda => matches!(actual, "float16" | "int8"),
    };
    if !valid {
        issue(
            issues,
            "translation.computeType",
            "選択したバックエンドではこの演算精度を利用できません",
        );
    }
}

fn validate_speech_capability(
    backend: SpeechBackend,
    capabilities: &CapabilityMatrix,
    require_implemented: bool,
    issues: &mut Vec<ValidationIssue>,
) {
    match capabilities
        .speech_backends
        .iter()
        .find(|item| item.backend == backend)
    {
        Some(capability) if !capability.available => issue(
            issues,
            "speech.backend",
            capability
                .reason
                .as_deref()
                .unwrap_or("選択した音声認識バックエンドは利用できません"),
        ),
        Some(capability) if require_implemented && !capability.implemented => issue(
            issues,
            "speech.backend",
            capability
                .reason
                .as_deref()
                .unwrap_or("選択した音声認識バックエンドは未統合です"),
        ),
        None => issue(issues, "speech.backend", "不明な音声認識バックエンドです"),
        _ => {}
    }
}

fn validate_translation_capability(
    backend: TranslationBackend,
    capabilities: &CapabilityMatrix,
    require_implemented: bool,
    issues: &mut Vec<ValidationIssue>,
) {
    match capabilities
        .translation_backends
        .iter()
        .find(|item| item.backend == backend)
    {
        Some(capability) if !capability.available => issue(
            issues,
            "translation.backend",
            capability
                .reason
                .as_deref()
                .unwrap_or("選択した翻訳バックエンドは利用できません"),
        ),
        Some(capability) if require_implemented && !capability.implemented => issue(
            issues,
            "translation.backend",
            capability
                .reason
                .as_deref()
                .unwrap_or("選択した翻訳バックエンドは未統合です"),
        ),
        None => issue(issues, "translation.backend", "不明な翻訳バックエンドです"),
        _ => {}
    }
}

fn issue(issues: &mut Vec<ValidationIssue>, field: &str, message: &str) {
    issues.push(ValidationIssue {
        field: field.into(),
        message: message.into(),
    });
}

#[cfg(not(windows))]
fn atomic_replace(temp_path: &Path, target_path: &Path) -> Result<(), String> {
    fs::rename(temp_path, target_path)
        .map_err(|error| format!("設定ファイルを置き換えられませんでした: {error}"))
}

#[cfg(windows)]
fn atomic_replace(temp_path: &Path, target_path: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;

    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    if !target_path.exists() {
        return fs::rename(temp_path, target_path)
            .map_err(|error| format!("設定ファイルを配置できませんでした: {error}"));
    }

    let source: Vec<u16> = temp_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let target: Vec<u16> = target_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let result = unsafe {
        MoveFileExW(
            source.as_ptr(),
            target.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if result == 0 {
        Err(format!(
            "設定ファイルを原子的に置き換えられませんでした: {}",
            std::io::Error::last_os_error()
        ))
    } else {
        Ok(())
    }
}

fn sync_parent(parent: &Path) {
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::{domain::Preset, hardware::build_capabilities};

    fn test_capabilities() -> CapabilityMatrix {
        build_capabilities(&crate::domain::HardwareProfile {
            os: "windows".into(),
            architecture: "x86_64".into(),
            cpu_name: "Test".into(),
            logical_cores: 8,
            total_memory_mb: 16_384,
            available_memory_mb: 8_192,
            is_on_battery: None,
            gpus: Vec::new(),
            npus: Vec::new(),
            detection_warnings: Vec::new(),
        })
    }

    #[test]
    fn default_settings_are_valid_and_repository_relative() {
        let settings = AppSettings::default();
        let issues = validate_settings(&settings, &test_capabilities(), true);

        assert!(issues.is_empty());
        assert!(settings.speech.model_path.starts_with("./model/"));
        assert!(settings.translation.model_path.starts_with("./model/"));
    }

    #[test]
    fn old_opus_mt_setting_is_migrated_to_nllb() {
        let mut settings = AppSettings::default();
        settings.translation.model = "opus-mt-ja-en".into();
        settings.translation.model_path = "./model/opus-mt-ja-en-ct2".into();

        migrate_unsupported_translation_model(&mut settings);

        assert_eq!(settings.translation.model, "nllb-200-distilled-600m");
        assert_eq!(
            settings.translation.model_path,
            "./model/nllb-200-distilled-600M-ct2"
        );
    }

    #[test]
    fn validation_reports_multiple_invalid_fields() {
        let mut settings = AppSettings::default();
        settings.audio.vad.threshold = 1.2;
        settings.audio.overlap_ms = settings.audio.chunk_ms;
        settings.subtitle.opacity = 0.1;

        let issues = validate_settings(&settings, &test_capabilities(), true);

        assert_eq!(issues.len(), 3);
    }

    #[test]
    fn validation_rejects_device_that_does_not_match_backend() {
        let mut settings = AppSettings::default();
        settings.speech.device = "cuda:0".into();
        settings.translation.device = "cpu".into();

        let issues = validate_settings(&settings, &test_capabilities(), true);

        assert!(issues.iter().any(|issue| issue.field == "speech.device"));
        assert!(
            issues
                .iter()
                .any(|issue| issue.field == "translation.device")
        );
    }

    #[test]
    fn apply_validation_rejects_unimplemented_mixed_audio() {
        let mut settings = AppSettings::default();
        settings.audio.source = AudioSource::Mixed;

        let issues = validate_settings(&settings, &test_capabilities(), true);

        assert!(issues.iter().any(|issue| issue.field == "audio.source"));
    }

    #[test]
    fn preset_maps_m1_to_metal_and_cpu_translation() {
        let settings = AppSettings::for_preset(Preset::M1Balanced);

        assert_eq!(settings.speech.backend, SpeechBackend::WhisperCppMetal);
        assert_eq!(
            settings.translation.backend,
            TranslationBackend::Ctranslate2Cpu
        );
        assert_eq!(settings.preset, Preset::M1Balanced);
    }

    #[test]
    fn persistence_round_trip_replaces_existing_settings() {
        let directory = tempdir().unwrap();
        let store = ConfigStore::new(directory.path());
        let original = AppSettings::default();
        store.save(&original).unwrap();

        let mut updated = original.clone();
        updated.preset = Preset::Custom;
        updated.subtitle.hold_ms = 8_000;
        store.save(&updated).unwrap();

        assert_eq!(store.load().unwrap(), updated);
        assert!(store.path().exists());
    }

    #[test]
    fn missing_persistence_file_returns_defaults() {
        let directory = tempdir().unwrap();
        let store = ConfigStore::new(directory.path());

        assert_eq!(store.load().unwrap(), AppSettings::default());
    }
}
