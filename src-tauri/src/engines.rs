use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};

use crate::{
    domain::{
        AppSettings, DetectedLanguage, NLLB_TRANSLATION_MODEL, OPUS_MT_JA_EN_TRANSLATION_MODEL,
        QUICKMT_JA_EN_TRANSLATION_MODEL, SpeechBackend, TranslationBackend,
        is_supported_translation_model,
    },
    runtime::{
        MockSpeechEngine, MockTranslationEngine, SpeechEngine, TranscriptOutput, TranslationEngine,
    },
    worker_client::{WorkerClient, WorkerClientError, WorkerCommand},
};

pub struct EngineEnvironment {
    repo_root: PathBuf,
    cache_directory: PathBuf,
    speech_worker: Mutex<Option<Arc<WorkerClient>>>,
    translation_worker: Mutex<Option<Arc<WorkerClient>>>,
}

impl EngineEnvironment {
    pub fn new(repo_root: PathBuf, cache_directory: PathBuf) -> Self {
        Self {
            repo_root,
            cache_directory,
            speech_worker: Mutex::new(None),
            translation_worker: Mutex::new(None),
        }
    }

    fn worker_for(
        &self,
        slot: &Mutex<Option<Arc<WorkerClient>>>,
    ) -> Result<Arc<WorkerClient>, String> {
        let mut worker = slot.lock().unwrap();
        if let Some(client) = worker.as_ref() {
            return Ok(client.clone());
        }
        fs::create_dir_all(&self.cache_directory)
            .map_err(|error| format!("worker cache directoryを作成できませんでした: {error}"))?;
        let command = WorkerCommand::discover(&self.repo_root, &self.cache_directory)
            .map_err(|error| error.to_string())?;
        let client = Arc::new(WorkerClient::new(command, Duration::from_secs(120)));
        client.ping().map_err(|error| error.to_string())?;
        *worker = Some(client.clone());
        Ok(client)
    }

    fn speech_worker(&self) -> Result<Arc<WorkerClient>, String> {
        self.worker_for(&self.speech_worker)
    }

    fn translation_worker(&self) -> Result<Arc<WorkerClient>, String> {
        self.worker_for(&self.translation_worker)
    }

    fn resolve_model_path(&self, configured: &str) -> PathBuf {
        let path = PathBuf::from(configured);
        if path.is_absolute() {
            path
        } else {
            self.repo_root.join(path)
        }
    }

    pub fn cancel_worker(&self) {
        if let Some(worker) = self.speech_worker.lock().unwrap().as_ref() {
            worker.cancel();
        }
        if let Some(worker) = self.translation_worker.lock().unwrap().as_ref() {
            worker.cancel();
        }
    }
}

pub fn discover_repo_root() -> PathBuf {
    let mut roots = Vec::new();
    if let Ok(current) = std::env::current_dir() {
        roots.extend(current.ancestors().map(Path::to_path_buf));
    }
    if let Ok(executable) = std::env::current_exe() {
        roots.extend(executable.ancestors().map(Path::to_path_buf));
    }
    roots
        .into_iter()
        .find(|root| {
            root.join("inference-worker")
                .join("pyproject.toml")
                .is_file()
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn create_speech_engine(
    settings: &AppSettings,
    environment: &EngineEnvironment,
) -> Result<Arc<dyn SpeechEngine>, String> {
    match settings.speech.backend {
        SpeechBackend::Mock => Ok(Arc::new(MockSpeechEngine)),
        SpeechBackend::OpenvinoNpu | SpeechBackend::OpenvinoGpu => {
            let backend = match settings.speech.backend {
                SpeechBackend::OpenvinoNpu => "openvino_npu",
                SpeechBackend::OpenvinoGpu => "openvino_gpu",
                _ => unreachable!(),
            };
            let model_path = environment.resolve_model_path(&settings.speech.model_path);
            ensure_model_directory(&model_path, "OpenVINO Whisper")?;
            let worker = environment.speech_worker()?;
            ensure_worker_backend(&worker, backend)?;
            Ok(Arc::new(WorkerSpeechEngine {
                backend: settings.speech.backend,
                worker,
                worker_backend: backend.into(),
                model_path,
                device: if settings.speech.backend == SpeechBackend::OpenvinoNpu {
                    "NPU".into()
                } else {
                    "GPU".into()
                },
                compute_type: normalize_worker_compute_type(&settings.speech.compute_type),
                beam_size: settings.speech.beam_size,
                cache_directory: environment.cache_directory.join("utterances"),
            }))
        }
        SpeechBackend::WhisperCppCpu
        | SpeechBackend::WhisperCppMetal
        | SpeechBackend::WhisperCppCuda => create_whisper_cpp_engine(
            settings,
            environment.resolve_model_path(&settings.speech.model_path),
        ),
    }
}

pub fn create_translation_engine(
    settings: &AppSettings,
    environment: &EngineEnvironment,
) -> Result<Option<Arc<dyn TranslationEngine>>, String> {
    if !settings.translation.enabled || settings.translation.backend == TranslationBackend::Disabled
    {
        return Ok(None);
    }
    match settings.translation.backend {
        TranslationBackend::Mock => Ok(Some(Arc::new(MockTranslationEngine))),
        TranslationBackend::Ctranslate2Cpu | TranslationBackend::Ctranslate2Cuda => {
            let backend = if settings.translation.backend == TranslationBackend::Ctranslate2Cuda {
                "ctranslate2_cuda"
            } else {
                "ctranslate2_cpu"
            };
            let model_path = environment.resolve_model_path(&settings.translation.model_path);
            ensure_translation_model_directory(&settings.translation.model, &model_path)?;
            let worker = environment.translation_worker()?;
            ensure_worker_backend(&worker, backend)?;
            Ok(Some(Arc::new(WorkerTranslationEngine {
                backend: settings.translation.backend,
                worker,
                worker_backend: backend.into(),
                model: settings.translation.model.clone(),
                model_path,
                compute_type: normalize_worker_compute_type(&settings.translation.compute_type),
                beam_size: settings.translation.beam_size,
            })))
        }
        TranslationBackend::Disabled => Ok(None),
    }
}

fn ensure_translation_model_directory(model: &str, path: &Path) -> Result<(), String> {
    if !is_supported_translation_model(model) {
        return Err(format!("未対応の翻訳モデルです: {model}"));
    }
    ensure_model_directory(path, "CTranslate2翻訳")?;
    if model == OPUS_MT_JA_EN_TRANSLATION_MODEL {
        for direction in ["ja-en", "en-ja"] {
            ensure_model_directory(&path.join(direction), "OPUS-MT")?;
        }
    }
    if model == QUICKMT_JA_EN_TRANSLATION_MODEL {
        for direction in ["ja-en", "en-ja"] {
            ensure_model_directory(&path.join(direction), "QuickMT")?;
        }
    }
    Ok(())
}

fn ensure_model_directory(path: &Path, label: &str) -> Result<(), String> {
    if path.is_dir() {
        Ok(())
    } else {
        Err(format!(
            "{label} model directoryが見つかりません: {}",
            path.display()
        ))
    }
}

fn ensure_worker_backend(worker: &WorkerClient, backend: &str) -> Result<(), String> {
    let probe = worker.probe().map_err(|error| error.to_string())?;
    let capability = &probe["backends"][backend];
    if capability["available"].as_bool() == Some(true) {
        Ok(())
    } else {
        Err(capability["reason"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("worker backend {backend} を利用できません")))
    }
}

fn normalize_worker_compute_type(value: &str) -> String {
    match value {
        "float16" | "float32" | "bfloat16" | "int8" | "int8_float16" | "int8_float32" => {
            value.into()
        }
        "q5_1" => "int8".into(),
        _ => "auto".into(),
    }
}

struct WorkerSpeechEngine {
    backend: SpeechBackend,
    worker: Arc<WorkerClient>,
    worker_backend: String,
    model_path: PathBuf,
    device: String,
    compute_type: String,
    beam_size: u16,
    cache_directory: PathBuf,
}

impl SpeechEngine for WorkerSpeechEngine {
    fn backend(&self) -> SpeechBackend {
        self.backend
    }

    fn transcribe(&self, audio: &[f32], _hint: Option<&str>) -> Result<TranscriptOutput, String> {
        let wav = TemporaryWav::create(&self.cache_directory, audio)?;
        let result = self
            .worker
            .request(
                "transcribe",
                json!({
                    "audioPath": wav.path(),
                    "backend": self.worker_backend,
                    "modelPath": self.model_path,
                    "device": self.device,
                    "language": Value::Null,
                    "computeType": self.compute_type,
                    "beamSize": self.beam_size,
                }),
            )
            .map_err(worker_error)?;
        let text = result["text"]
            .as_str()
            .ok_or_else(|| "worker transcribe resultにtextがありません".to_owned())?
            .trim()
            .to_owned();
        let language = map_detected_language(result.get("language").and_then(Value::as_str));
        Ok(TranscriptOutput { text, language })
    }

    fn warmup(&self) -> Result<(), String> {
        match self.worker.request(
            "warmup",
            json!({
                "speech": {
                    "backend": self.worker_backend,
                    "modelPath": self.model_path,
                    "device": self.device,
                    "computeType": self.compute_type,
                    "beamSize": self.beam_size,
                }
            }),
        ) {
            Ok(_) => Ok(()),
            // A cancellation means another apply_settings / stop_session
            // superseded this warmup, so its follow-up warmup will finish the
            // job; do not surface it as a failure.
            Err(WorkerClientError::Cancelled(_)) => Ok(()),
            Err(error) => Err(worker_error(error)),
        }
    }
}

struct WorkerTranslationEngine {
    backend: TranslationBackend,
    worker: Arc<WorkerClient>,
    worker_backend: String,
    model: String,
    model_path: PathBuf,
    compute_type: String,
    beam_size: u16,
}

impl TranslationEngine for WorkerTranslationEngine {
    fn backend(&self) -> TranslationBackend {
        self.backend
    }

    fn translate(&self, text: &str, source: &DetectedLanguage) -> Result<String, String> {
        let (source_language, target_language) = translation_direction(&self.model, source)?;
        let result = self
            .worker
            .request(
                "translate",
                json!({
                    "text": text,
                    "sourceLanguage": source_language,
                    "targetLanguage": target_language,
                    "backend": self.worker_backend,
                    "model": self.model,
                    "modelPath": self.model_path,
                    "computeType": self.compute_type,
                    "beamSize": self.beam_size,
                }),
            )
            .map_err(worker_error)?;
        result["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| "worker translate resultにtextがありません".into())
    }

    fn warmup(&self) -> Result<(), String> {
        match self.worker.request(
            "warmup",
            json!({
                "translation": {
                    "backend": self.worker_backend,
                    "model": self.model,
                    "modelPath": self.model_path,
                    "computeType": self.compute_type,
                    "beamSize": self.beam_size,
                    "sourceLanguages": ["jpn_Jpan", "eng_Latn"],
                }
            }),
        ) {
            Ok(_) => Ok(()),
            Err(WorkerClientError::Cancelled(_)) => Ok(()),
            Err(error) => Err(worker_error(error)),
        }
    }
}

fn worker_error(error: WorkerClientError) -> String {
    match error {
        WorkerClientError::Request {
            id,
            code,
            message,
            details,
            ..
        } => format!(
            "request {id} {code}: {message} ({})",
            details.unwrap_or(Value::Null)
        ),
        other => other.to_string(),
    }
}

fn map_detected_language(language: Option<&str>) -> DetectedLanguage {
    let raw = match language {
        Some(value) => value.trim(),
        None => return DetectedLanguage::Unknown,
    };
    if raw.is_empty() {
        return DetectedLanguage::Unknown;
    }
    let normalized = normalize_language_code(raw);
    if is_japanese_code(&normalized) {
        DetectedLanguage::Japanese
    } else {
        DetectedLanguage::non_japanese(normalized)
    }
}

fn normalize_language_code(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let trimmed = lower.trim_start_matches("<|").trim_end_matches("|>");
    match trimmed {
        "eng" | "english" | "eng_latn" => "en".to_owned(),
        "jpn" | "japanese" | "jpn_jpan" | "日本語" => "ja".to_owned(),
        other => other
            .split(&['-', '_'][..])
            .next()
            .unwrap_or(other)
            .to_owned(),
    }
}

fn is_japanese_code(code: &str) -> bool {
    matches!(code, "ja" | "jpn")
}

fn translation_direction(
    model: &str,
    language: &DetectedLanguage,
) -> Result<(String, String), String> {
    match model {
        NLLB_TRANSLATION_MODEL => nllb_direction(language),
        OPUS_MT_JA_EN_TRANSLATION_MODEL => opus_mt_direction(language),
        QUICKMT_JA_EN_TRANSLATION_MODEL => opus_mt_direction(language),
        _ => Err(format!("未対応の翻訳モデルです: {model}")),
    }
}

fn opus_mt_direction(language: &DetectedLanguage) -> Result<(String, String), String> {
    match language {
        DetectedLanguage::Japanese => Ok(("jpn_Jpan".to_owned(), "eng_Latn".to_owned())),
        DetectedLanguage::NonJapanese { code } if code.as_deref() == Some("en") => {
            Ok(("eng_Latn".to_owned(), "jpn_Jpan".to_owned()))
        }
        DetectedLanguage::NonJapanese { code } => Err(format!(
            "OPUS-MT高速モデルは英語と日本語だけに対応しています ({})",
            code.as_deref().unwrap_or("不明")
        )),
        DetectedLanguage::Unknown => Err("言語を判定できなかったため翻訳を実行しません".into()),
    }
}

fn nllb_direction(language: &DetectedLanguage) -> Result<(String, String), String> {
    match language {
        DetectedLanguage::Japanese => Ok(("jpn_Jpan".to_owned(), "eng_Latn".to_owned())),
        DetectedLanguage::NonJapanese { code } => {
            let code = code
                .as_deref()
                .ok_or_else(|| "言語コードが取得できなかったため翻訳を実行しません".to_owned())?;
            let source = nllb_source_code(code).ok_or_else(|| {
                format!("NLLBが対応していない言語 ({code}) のため翻訳を実行しません")
            })?;
            Ok((source.to_owned(), "jpn_Jpan".to_owned()))
        }
        DetectedLanguage::Unknown => Err("言語を判定できなかったため翻訳を実行しません".into()),
    }
}

fn nllb_source_code(whisper_code: &str) -> Option<&'static str> {
    match whisper_code {
        "en" => Some("eng_Latn"),
        "zh" => Some("zho_Hans"),
        "ko" => Some("kor_Hang"),
        "es" => Some("spa_Latn"),
        "fr" => Some("fra_Latn"),
        "de" => Some("deu_Latn"),
        "pt" => Some("por_Latn"),
        "ru" => Some("rus_Cyrl"),
        "it" => Some("ita_Latn"),
        "nl" => Some("nld_Latn"),
        "tr" => Some("tur_Latn"),
        "vi" => Some("vie_Latn"),
        "th" => Some("tha_Thai"),
        "id" => Some("ind_Latn"),
        "hi" => Some("hin_Deva"),
        "ar" => Some("arb_Arab"),
        "pl" => Some("pol_Latn"),
        "sv" => Some("swe_Latn"),
        "fi" => Some("fin_Latn"),
        "da" => Some("dan_Latn"),
        "no" | "nb" => Some("nob_Latn"),
        "nn" => Some("nno_Latn"),
        "uk" => Some("ukr_Cyrl"),
        "cs" => Some("ces_Latn"),
        "el" => Some("ell_Grek"),
        "he" | "iw" => Some("heb_Hebr"),
        "ro" => Some("ron_Latn"),
        "hu" => Some("hun_Latn"),
        "ms" => Some("zsm_Latn"),
        "ta" => Some("tam_Taml"),
        "fa" => Some("pes_Arab"),
        "ur" => Some("urd_Arab"),
        "bn" => Some("ben_Beng"),
        "tl" => Some("tgl_Latn"),
        "ca" => Some("cat_Latn"),
        _ => None,
    }
}

struct TemporaryWav {
    path: PathBuf,
}

impl TemporaryWav {
    fn create(directory: &Path, audio: &[f32]) -> Result<Self, String> {
        fs::create_dir_all(directory)
            .map_err(|error| format!("一時音声ディレクトリを作成できませんでした: {error}"))?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = directory.join(format!("utterance-{}-{nonce}.wav", std::process::id()));
        let temporary = Self { path };
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&temporary.path, spec)
            .map_err(|error| format!("一時WAVを作成できませんでした: {error}"))?;
        for sample in audio {
            let pcm = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer
                .write_sample(pcm)
                .map_err(|error| format!("一時WAVへ書き込めませんでした: {error}"))?;
        }
        writer
            .finalize()
            .map_err(|error| format!("一時WAVを確定できませんでした: {error}"))?;
        Ok(temporary)
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TemporaryWav {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(any(
    feature = "whisper-cpu",
    feature = "whisper-metal",
    feature = "whisper-cuda"
))]
struct WhisperCppEngine {
    backend: SpeechBackend,
    context: whisper_rs::WhisperContext,
    beam_size: u16,
    threads: i32,
}

#[cfg(any(
    feature = "whisper-cpu",
    feature = "whisper-metal",
    feature = "whisper-cuda"
))]
impl SpeechEngine for WhisperCppEngine {
    fn backend(&self) -> SpeechBackend {
        self.backend
    }

    fn transcribe(&self, audio: &[f32], _hint: Option<&str>) -> Result<TranscriptOutput, String> {
        use whisper_rs::{FullParams, SamplingStrategy};

        let mut state = self
            .context
            .create_state()
            .map_err(|error| error.to_string())?;
        let mut params = FullParams::new(SamplingStrategy::BeamSearch {
            beam_size: self.beam_size as i32,
            patience: -1.0,
        });
        params.set_n_threads(self.threads);
        params.set_language(Some("auto"));
        params.set_detect_language(false);
        params.set_translate(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        state
            .full(params, audio)
            .map_err(|error| error.to_string())?;
        let text = state
            .as_iter()
            .map(|segment| segment.to_string())
            .collect::<String>()
            .trim()
            .to_owned();
        let language =
            map_detected_language(whisper_rs::get_lang_str(state.full_lang_id_from_state()));
        Ok(TranscriptOutput { text, language })
    }
}

fn create_whisper_cpp_engine(
    settings: &AppSettings,
    model_path: PathBuf,
) -> Result<Arc<dyn SpeechEngine>, String> {
    if !whisper_feature_enabled(settings.speech.backend) {
        return Err(format!(
            "{:?} は対応するCargo featureなしでビルドされています",
            settings.speech.backend
        ));
    }
    if !model_path.is_file() {
        return Err(format!(
            "GGML model fileが見つかりません: {}",
            model_path.display()
        ));
    }
    create_compiled_whisper_engine(settings, model_path)
}

#[cfg(any(
    feature = "whisper-cpu",
    feature = "whisper-metal",
    feature = "whisper-cuda"
))]
fn create_compiled_whisper_engine(
    settings: &AppSettings,
    model_path: PathBuf,
) -> Result<Arc<dyn SpeechEngine>, String> {
    let context = whisper_rs::WhisperContext::new_with_params(
        &model_path,
        whisper_rs::WhisperContextParameters::default(),
    )
    .map_err(|error| format!("GGML modelをロードできませんでした: {error}"))?;
    Ok(Arc::new(WhisperCppEngine {
        backend: settings.speech.backend,
        context,
        beam_size: settings.speech.beam_size,
        threads: settings.speech.threads.map(i32::from).unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(4, |count| count.get() as i32)
        }),
    }))
}

#[cfg(not(any(
    feature = "whisper-cpu",
    feature = "whisper-metal",
    feature = "whisper-cuda"
)))]
fn create_compiled_whisper_engine(
    _settings: &AppSettings,
    _model_path: PathBuf,
) -> Result<Arc<dyn SpeechEngine>, String> {
    Err("whisper.cpp supportはこのbuildに含まれていません".into())
}

pub fn whisper_feature_enabled(backend: SpeechBackend) -> bool {
    match backend {
        SpeechBackend::WhisperCppCpu => cfg!(feature = "whisper-cpu"),
        SpeechBackend::WhisperCppMetal => cfg!(feature = "whisper-metal"),
        SpeechBackend::WhisperCppCuda => cfg!(feature = "whisper-cuda"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_mapping_normalizes_codes_and_flags_non_japanese() {
        assert_eq!(
            map_detected_language(Some("ja")),
            DetectedLanguage::Japanese
        );
        assert_eq!(
            map_detected_language(Some("<|jpn|>")),
            DetectedLanguage::Japanese
        );
        assert_eq!(
            map_detected_language(Some("en")),
            DetectedLanguage::non_japanese("en")
        );
        assert_eq!(
            map_detected_language(Some("zh-Hans")),
            DetectedLanguage::non_japanese("zh")
        );
        assert_eq!(map_detected_language(None), DetectedLanguage::Unknown);
        assert_eq!(map_detected_language(Some("")), DetectedLanguage::Unknown);
    }

    #[test]
    fn nllb_direction_targets_english_from_japanese_and_japanese_otherwise() {
        assert!(nllb_direction(&DetectedLanguage::Unknown).is_err());
        assert_eq!(
            nllb_direction(&DetectedLanguage::Japanese).unwrap(),
            ("jpn_Jpan".to_owned(), "eng_Latn".to_owned())
        );
        assert_eq!(
            nllb_direction(&DetectedLanguage::non_japanese("en")).unwrap(),
            ("eng_Latn".to_owned(), "jpn_Jpan".to_owned())
        );
        assert_eq!(
            nllb_direction(&DetectedLanguage::non_japanese("zh")).unwrap(),
            ("zho_Hans".to_owned(), "jpn_Jpan".to_owned())
        );
        assert_eq!(
            nllb_direction(&DetectedLanguage::non_japanese("ko")).unwrap(),
            ("kor_Hang".to_owned(), "jpn_Jpan".to_owned())
        );
        assert!(nllb_direction(&DetectedLanguage::non_japanese("xx")).is_err());
    }

    #[test]
    fn opus_mt_only_accepts_japanese_and_english_and_keeps_the_same_direction_contract() {
        assert_eq!(
            translation_direction("opus-mt-ja-en", &DetectedLanguage::Japanese).unwrap(),
            ("jpn_Jpan".to_owned(), "eng_Latn".to_owned())
        );
        assert_eq!(
            translation_direction("opus-mt-ja-en", &DetectedLanguage::non_japanese("en")).unwrap(),
            ("eng_Latn".to_owned(), "jpn_Jpan".to_owned())
        );
        assert!(
            translation_direction("opus-mt-ja-en", &DetectedLanguage::non_japanese("ko")).is_err()
        );
    }

    #[test]
    fn quickmt_only_accepts_japanese_and_english_and_keeps_the_same_direction_contract() {
        assert_eq!(
            translation_direction(QUICKMT_JA_EN_TRANSLATION_MODEL, &DetectedLanguage::Japanese)
                .unwrap(),
            ("jpn_Jpan".to_owned(), "eng_Latn".to_owned())
        );
        assert_eq!(
            translation_direction(
                QUICKMT_JA_EN_TRANSLATION_MODEL,
                &DetectedLanguage::non_japanese("en")
            )
            .unwrap(),
            ("eng_Latn".to_owned(), "jpn_Jpan".to_owned())
        );
        assert!(
            translation_direction(
                QUICKMT_JA_EN_TRANSLATION_MODEL,
                &DetectedLanguage::non_japanese("ko")
            )
            .is_err()
        );
    }

    #[test]
    fn worker_compute_type_does_not_forward_ggml_quantization() {
        assert_eq!(normalize_worker_compute_type("q5_1"), "int8");
        assert_eq!(normalize_worker_compute_type("float16"), "float16");
    }

    #[test]
    fn default_build_reports_whisper_feature_as_disabled() {
        if !cfg!(feature = "whisper-cpu") {
            assert!(!whisper_feature_enabled(SpeechBackend::WhisperCppCpu));
        }
    }
}
