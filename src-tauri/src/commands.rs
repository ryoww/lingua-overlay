use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use tauri::{AppHandle, Emitter, Manager, State};

use crate::{
    audio_session::{
        AudioSession, list_audio_input_devices as discover_audio_input_devices,
        list_audio_output_devices as discover_audio_output_devices, validate_audio_source,
    },
    config::{ConfigStore, validate_settings},
    domain::{
        AppSettings, AppSnapshot, AudioDeviceInfo, BenchmarkResult, CapabilityMatrix, CommandError,
        HardwareProfile, OverlaySettings, RuntimePhase, RuntimeStatus,
    },
    engines::{
        EngineEnvironment, create_speech_engine, create_translation_engine, discover_repo_root,
    },
    runtime::{
        EVENT_APP_SNAPSHOT, EVENT_RUNTIME_STATUS, EVENT_SUBTITLE_UPDATE, RuntimeController,
        SpeechEngine, TranslationEngine, ensure_mock_benchmark_settings, run_mock_benchmark,
        spawn_mock_session,
    },
};

pub struct AppState {
    pub config: ConfigStore,
    pub hardware: HardwareProfile,
    pub capabilities: CapabilityMatrix,
    pub runtime: Arc<RuntimeController>,
    pub engines: Arc<EngineEnvironment>,
    session: Mutex<Option<AudioSession>>,
    prepared: Mutex<Option<PreparedEngines>>,
}

#[derive(Clone)]
struct PreparedEngines {
    settings: AppSettings,
    speech: Arc<dyn SpeechEngine>,
    translation: Option<Arc<dyn TranslationEngine>>,
}

impl AppState {
    pub fn new(
        config_dir: PathBuf,
        cache_dir: PathBuf,
        hardware: HardwareProfile,
        capabilities: CapabilityMatrix,
    ) -> Self {
        let config = ConfigStore::new(config_dir);
        let settings = config.load().unwrap_or_default();
        Self {
            config,
            hardware,
            capabilities,
            runtime: Arc::new(RuntimeController::new(settings)),
            engines: Arc::new(EngineEnvironment::new(discover_repo_root(), cache_dir)),
            session: Mutex::new(None),
            prepared: Mutex::new(None),
        }
    }

    pub fn snapshot(&self) -> AppSnapshot {
        AppSnapshot {
            settings: self.runtime.settings(),
            hardware: self.hardware.clone(),
            capabilities: self.capabilities.clone(),
            runtime: self.runtime.status(),
            subtitle: self.runtime.subtitle(),
        }
    }

    fn prepare(&self, settings: &AppSettings) -> Result<PreparedEngines, String> {
        if let Some(prepared) = self
            .prepared
            .lock()
            .unwrap()
            .as_ref()
            .filter(|prepared| prepared.settings == *settings)
        {
            return Ok(prepared.clone());
        }
        Ok(PreparedEngines {
            settings: settings.clone(),
            speech: create_speech_engine(settings, &self.engines)?,
            translation: create_translation_engine(settings, &self.engines)?,
        })
    }

    fn stop_audio_session(&self) {
        self.engines.cancel_worker();
        self.session.lock().unwrap().take();
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        self.engines.cancel_worker();
        self.session.get_mut().ok().and_then(Option::take);
    }
}

#[tauri::command]
pub fn get_app_snapshot(state: State<'_, AppState>) -> AppSnapshot {
    state.snapshot()
}

#[tauri::command]
pub fn list_audio_input_devices() -> Result<Vec<AudioDeviceInfo>, CommandError> {
    discover_audio_input_devices().map_err(|error| CommandError::new("audio_devices_failed", error))
}

#[tauri::command]
pub fn list_audio_output_devices() -> Result<Vec<AudioDeviceInfo>, CommandError> {
    discover_audio_output_devices()
        .map_err(|error| CommandError::new("audio_devices_failed", error))
}

#[tauri::command]
pub fn save_settings(
    _app: AppHandle,
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<(), CommandError> {
    let issues = validate_settings(&settings, &state.capabilities, false);
    if !issues.is_empty() {
        return Err(CommandError::validation(issues));
    }
    state
        .config
        .save(&settings)
        .map_err(|error| CommandError::new("persistence_failed", error))?;
    Ok(())
}

#[tauri::command]
pub fn apply_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<AppSnapshot, CommandError> {
    apply_settings_inner(&app, &state, settings)
}

pub fn apply_settings_inner(
    app: &AppHandle,
    state: &AppState,
    settings: AppSettings,
) -> Result<AppSnapshot, CommandError> {
    let issues = validate_settings(&settings, &state.capabilities, true);
    if !issues.is_empty() {
        return Err(CommandError::validation(issues));
    }

    let prepared = state
        .prepare(&settings)
        .map_err(|error| CommandError::new("apply_failed", error))?;
    let loading = state.runtime.begin_loading();
    let _ = app.emit(EVENT_RUNTIME_STATUS, &loading);
    let _ = app.emit(EVENT_APP_SNAPSHOT, state.snapshot());
    state.stop_audio_session();
    if let Err(error) = state.config.save(&settings) {
        let status = state.runtime.fail_loading(error.clone());
        let _ = app.emit(EVENT_RUNTIME_STATUS, &status);
        return Err(CommandError::new("persistence_failed", error));
    }

    let status_after_apply = state
        .runtime
        .set_settings_preserving_phase(settings.clone());
    let warmup_generation = status_after_apply.generation_id;
    *state.prepared.lock().unwrap() = Some(prepared.clone());
    let snapshot = state.snapshot();
    publish_all(app, &snapshot);

    // Warm up model weights on the target device in the background so the
    // first transcribe/translate call does not pay the model-load cost.
    // Runtime phase stays Loading until warmup completes.
    spawn_warmup(
        app.clone(),
        state.runtime.clone(),
        prepared,
        warmup_generation,
    );

    Ok(snapshot)
}

fn spawn_warmup(
    app: AppHandle,
    runtime: Arc<RuntimeController>,
    prepared: PreparedEngines,
    generation: u64,
) {
    std::thread::spawn(move || {
        let warmup_error = warmup_engines(prepared);
        // If a newer apply_settings started (generation changed), the newer
        // warmup thread is responsible for finalizing runtime state — do not
        // clobber it from this stale thread.
        if runtime.status().generation_id != generation {
            return;
        }
        let status = match warmup_error {
            Some(message) => runtime.fail_loading(message),
            None => runtime.finish_loading(generation),
        };
        let _ = app.emit(EVENT_RUNTIME_STATUS, &status);
    });
}

fn warmup_engines(prepared: PreparedEngines) -> Option<String> {
    let speech = prepared.speech.clone();
    let translation = prepared.translation.clone();
    let speech_thread = std::thread::spawn(move || speech.warmup());
    let translation_thread =
        translation.map(|translation| std::thread::spawn(move || translation.warmup()));

    let speech_result = speech_thread
        .join()
        .unwrap_or_else(|_| Err("STT warmup threadが異常終了しました".into()));
    let translation_result = translation_thread
        .map(|thread| {
            thread
                .join()
                .unwrap_or_else(|_| Err("翻訳 warmup threadが異常終了しました".into()))
        })
        .unwrap_or(Ok(()));
    speech_result
        .err()
        .map(|error| format!("STT warmup失敗: {error}"))
        .or_else(|| {
            translation_result
                .err()
                .map(|error| format!("翻訳 warmup失敗: {error}"))
        })
}

#[tauri::command]
pub fn start_session(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RuntimeStatus, CommandError> {
    start_session_inner(&app, &state).map(|snapshot| snapshot.runtime)
}

pub fn start_session_inner(app: &AppHandle, state: &AppState) -> Result<AppSnapshot, CommandError> {
    let settings = state.runtime.settings();
    let issues = validate_settings(&settings, &state.capabilities, true);
    if !issues.is_empty() {
        return Err(CommandError::validation(issues));
    }
    if settings.speech.backend != crate::domain::SpeechBackend::Mock {
        validate_audio_source(settings.audio.source)
            .map_err(|message| CommandError::new("audio_source_unimplemented", message))?;
    }
    let prepared = state
        .prepare(&settings)
        .map_err(|error| CommandError::new("engine_unavailable", error))?;
    *state.prepared.lock().unwrap() = Some(prepared.clone());
    state.stop_audio_session();
    let (generation, _) = state.runtime.start();
    if settings.speech.backend == crate::domain::SpeechBackend::Mock {
        spawn_mock_session(
            app.clone(),
            state.runtime.clone(),
            generation,
            prepared.speech,
            prepared.translation,
        );
    } else {
        let session = AudioSession::start(
            app.clone(),
            state.runtime.clone(),
            generation,
            &settings,
            prepared.speech,
            prepared.translation,
        )
        .map_err(|error| {
            state.runtime.stop();
            let code = if settings.audio.source == crate::domain::AudioSource::System
                && !cfg!(any(windows, target_os = "macos"))
            {
                "audio_source_unimplemented"
            } else {
                "audio_start_failed"
            };
            CommandError::new(code, error)
        })?;
        *state.session.lock().unwrap() = Some(session);
    }
    let snapshot = state.snapshot();
    publish_all(app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn stop_session(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RuntimeStatus, CommandError> {
    Ok(stop_session_inner(&app, &state).runtime)
}

pub fn stop_session_inner(app: &AppHandle, state: &AppState) -> AppSnapshot {
    state.stop_audio_session();
    state.runtime.stop();
    let snapshot = state.snapshot();
    publish_all(app, &snapshot);
    snapshot
}

#[tauri::command]
pub fn set_overlay_state(
    app: AppHandle,
    state: State<'_, AppState>,
    locked: Option<bool>,
    visible: Option<bool>,
) -> Result<(), CommandError> {
    set_overlay_state_inner(&app, &state, locked, visible).map(|_| ())
}

pub fn set_overlay_state_inner(
    app: &AppHandle,
    state: &AppState,
    locked: Option<bool>,
    visible: Option<bool>,
) -> Result<AppSnapshot, CommandError> {
    let current = state.runtime.settings();
    let desired = OverlaySettings {
        locked: locked.unwrap_or(current.overlay.locked),
        visible: visible.unwrap_or(current.overlay.visible),
    };
    apply_overlay_window(app, &desired)?;
    let settings = state.runtime.update_overlay(locked, visible);
    state
        .config
        .save(&settings)
        .map_err(|error| CommandError::new("persistence_failed", error))?;
    let snapshot = state.snapshot();
    publish_all(app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn run_benchmark(
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<BenchmarkResult, CommandError> {
    let issues = validate_settings(&settings, &state.capabilities, true);
    if !issues.is_empty() {
        return Err(CommandError::validation(issues));
    }
    ensure_mock_benchmark_settings(&settings)
        .map_err(|error| CommandError::new("benchmark_audio_sample_required", error))?;
    let prepared = state
        .prepare(&settings)
        .map_err(|error| CommandError::new("engine_unavailable", error))?;
    run_mock_benchmark(prepared.speech.as_ref(), prepared.translation.as_deref())
        .map_err(|error| CommandError::new("benchmark_audio_sample_required", error))
}

#[tauri::command]
pub fn inject_demo_subtitle(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), CommandError> {
    let subtitle = state.runtime.inject_subtitle();
    app.emit(EVENT_SUBTITLE_UPDATE, &subtitle)
        .map_err(|error| CommandError::new("event_failed", error.to_string()))?;
    let _ = app.emit(EVENT_APP_SNAPSHOT, state.snapshot());
    Ok(())
}

pub fn apply_overlay_window(
    app: &AppHandle,
    overlay: &OverlaySettings,
) -> Result<(), CommandError> {
    let window = app
        .get_webview_window("overlay")
        .ok_or_else(|| CommandError::new("overlay_missing", "overlayウィンドウが見つかりません"))?;
    if overlay.visible {
        window
            .show()
            .map_err(|error| CommandError::new("overlay_failed", error.to_string()))?;
    } else {
        window
            .hide()
            .map_err(|error| CommandError::new("overlay_failed", error.to_string()))?;
    }
    window
        .set_ignore_cursor_events(overlay.locked)
        .map_err(|error| CommandError::new("overlay_failed", error.to_string()))?;
    window
        .set_focusable(!overlay.locked)
        .map_err(|error| CommandError::new("overlay_failed", error.to_string()))?;
    Ok(())
}

pub fn toggle_session(app: &AppHandle) {
    let state = app.state::<AppState>();
    if state.runtime.status().phase == RuntimePhase::Running {
        let _ = stop_session_inner(app, &state);
    } else {
        let _ = start_session_inner(app, &state);
    }
}

pub fn toggle_overlay_lock(app: &AppHandle) {
    let state = app.state::<AppState>();
    let locked = !state.runtime.settings().overlay.locked;
    let _ = set_overlay_state_inner(app, &state, Some(locked), None);
}

pub fn toggle_overlay_visibility(app: &AppHandle) {
    let state = app.state::<AppState>();
    let visible = !state.runtime.settings().overlay.visible;
    let _ = set_overlay_state_inner(app, &state, None, Some(visible));
}

pub fn shutdown(app: &AppHandle) {
    let state = app.state::<AppState>();
    state.stop_audio_session();
    state.runtime.stop();
}

fn publish_all(app: &AppHandle, snapshot: &AppSnapshot) {
    let _ = app.emit(EVENT_RUNTIME_STATUS, &snapshot.runtime);
    let _ = app.emit(EVENT_SUBTITLE_UPDATE, &snapshot.subtitle);
    let _ = app.emit(EVENT_APP_SNAPSHOT, snapshot);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{DetectedLanguage, SpeechBackend, TranslationBackend};
    use crate::runtime::{SpeechEngine, TranscriptOutput, TranslationEngine};
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    struct WarmupSpeech {
        barrier: Arc<Barrier>,
    }

    impl SpeechEngine for WarmupSpeech {
        fn backend(&self) -> SpeechBackend {
            SpeechBackend::Mock
        }

        fn transcribe(
            &self,
            _audio: &[f32],
            _hint: Option<&str>,
        ) -> Result<TranscriptOutput, String> {
            Ok(TranscriptOutput {
                text: String::new(),
                language: DetectedLanguage::Unknown,
            })
        }

        fn warmup(&self) -> Result<(), String> {
            self.barrier.wait();
            Ok(())
        }
    }

    struct WarmupTranslation {
        barrier: Arc<Barrier>,
    }

    impl TranslationEngine for WarmupTranslation {
        fn backend(&self) -> TranslationBackend {
            TranslationBackend::Mock
        }

        fn translate(&self, _text: &str, _source: &DetectedLanguage) -> Result<String, String> {
            Ok(String::new())
        }

        fn warmup(&self) -> Result<(), String> {
            self.barrier.wait();
            Ok(())
        }
    }

    #[test]
    fn warmup_runs_speech_and_translation_concurrently() {
        let barrier = Arc::new(Barrier::new(2));
        let prepared = PreparedEngines {
            settings: AppSettings::default(),
            speech: Arc::new(WarmupSpeech {
                barrier: barrier.clone(),
            }),
            translation: Some(Arc::new(WarmupTranslation { barrier })),
        };
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || sender.send(warmup_engines(prepared)).unwrap());

        assert_eq!(receiver.recv_timeout(Duration::from_secs(1)).unwrap(), None);
    }
}
