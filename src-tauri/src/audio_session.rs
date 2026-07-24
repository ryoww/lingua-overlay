use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use cpal::{
    FromSample, Sample, SampleFormat, SizedSample, Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use tauri::{AppHandle, Runtime};

use crate::{
    audio_processing::{EnergyVad, LinearResampler, VadEvent, mix_interleaved_to_mono},
    domain::{AppSettings, AudioDeviceInfo, AudioSource},
    runtime::{RuntimeController, SpeechEngine, TranslationEngine},
};

pub struct AudioSession {
    streams: Vec<Stream>,
    stop: Arc<AtomicBool>,
    processor: Option<JoinHandle<()>>,
    speech_inference: Option<JoinHandle<()>>,
    translation_inference: Option<JoinHandle<()>>,
}

const INFERENCE_QUEUE_CAPACITY: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueuePushResult {
    len: usize,
    dropped: usize,
}

#[derive(Debug)]
struct LatestQueueState<T> {
    items: VecDeque<T>,
}

struct LatestQueueInner<T> {
    state: Mutex<LatestQueueState<T>>,
    available: Condvar,
    capacity: usize,
}

#[derive(Clone)]
struct LatestQueueSender<T> {
    inner: Arc<LatestQueueInner<T>>,
}

struct LatestQueueReceiver<T> {
    inner: Arc<LatestQueueInner<T>>,
}

fn latest_queue<T>(capacity: usize) -> (LatestQueueSender<T>, LatestQueueReceiver<T>) {
    assert!(capacity > 0, "latest queue capacity must be positive");
    let inner = Arc::new(LatestQueueInner {
        state: Mutex::new(LatestQueueState {
            items: VecDeque::with_capacity(capacity),
        }),
        available: Condvar::new(),
        capacity,
    });
    (
        LatestQueueSender {
            inner: inner.clone(),
        },
        LatestQueueReceiver { inner },
    )
}

impl<T> LatestQueueSender<T> {
    fn push_latest(&self, item: T) -> QueuePushResult {
        let mut state = self.inner.state.lock().unwrap();
        let dropped = if state.items.len() >= self.inner.capacity {
            state.items.pop_front();
            1
        } else {
            0
        };
        state.items.push_back(item);
        let result = QueuePushResult {
            len: state.items.len(),
            dropped,
        };
        self.inner.available.notify_one();
        result
    }
}

impl<T> LatestQueueReceiver<T> {
    fn recv_timeout(&self, timeout: Duration) -> Result<T, QueueReceiveError> {
        let state = self.inner.state.lock().unwrap();
        let (mut state, wait_result) = self
            .inner
            .available
            .wait_timeout_while(state, timeout, |state| state.items.is_empty())
            .unwrap();
        if let Some(item) = state.items.pop_front() {
            return Ok(item);
        }
        if wait_result.timed_out() {
            Err(QueueReceiveError::Timeout)
        } else {
            Err(QueueReceiveError::Disconnected)
        }
    }

    fn len(&self) -> usize {
        self.inner.state.lock().unwrap().items.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueReceiveError {
    Timeout,
    Disconnected,
}

#[derive(Debug, Default)]
struct QueueDepth {
    speech: AtomicUsize,
    translation: AtomicUsize,
}

impl QueueDepth {
    fn set_speech(&self, depth: usize) {
        self.speech.store(depth, Ordering::SeqCst);
    }

    fn set_translation(&self, depth: usize) {
        self.translation.store(depth, Ordering::SeqCst);
    }

    fn total(&self) -> usize {
        self.speech.load(Ordering::SeqCst) + self.translation.load(Ordering::SeqCst)
    }
}

struct TranslationJob {
    utterance_id: u64,
    transcript: crate::runtime::TranscriptOutput,
    stt_rtf: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceCollection {
    Input,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigDirection {
    Input,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CapturePlan {
    Single {
        devices: DeviceCollection,
        config: ConfigDirection,
    },
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureChannel {
    Microphone,
    System,
}

impl From<AudioSource> for CaptureChannel {
    fn from(source: AudioSource) -> Self {
        match source {
            AudioSource::Microphone => Self::Microphone,
            AudioSource::System => Self::System,
            AudioSource::Mixed => unreachable!("mixed input has two capture channels"),
        }
    }
}

#[derive(Debug)]
struct CapturedChunk {
    channel: CaptureChannel,
    sample_rate: u32,
    samples: Vec<f32>,
}

fn capture_plan(source: AudioSource, system_supported: bool) -> Result<CapturePlan, String> {
    match source {
        AudioSource::Microphone => Ok(CapturePlan::Single {
            devices: DeviceCollection::Input,
            config: ConfigDirection::Input,
        }),
        AudioSource::System if system_supported => Ok(CapturePlan::Single {
            devices: DeviceCollection::Output,
            config: ConfigDirection::Output,
        }),
        AudioSource::System => {
            Err("システム音声loopbackはWindowsとmacOS 14.6以降でのみ利用できます".into())
        }
        AudioSource::Mixed if system_supported => Ok(CapturePlan::Mixed),
        AudioSource::Mixed => {
            Err("マイク＋システム音声の混合入力はWindowsとmacOS 14.6以降でのみ利用できます".into())
        }
    }
}

pub fn validate_audio_source(source: AudioSource) -> Result<(), String> {
    capture_plan(source, cfg!(any(windows, target_os = "macos"))).map(|_| ())
}

pub fn list_audio_input_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    list_audio_devices(&host, DeviceCollection::Input)
}

pub fn list_audio_output_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    list_audio_devices(&host, DeviceCollection::Output)
}

impl AudioSession {
    pub fn start<R: Runtime>(
        app: AppHandle<R>,
        controller: Arc<RuntimeController>,
        generation: u64,
        settings: &AppSettings,
        speech: Arc<dyn SpeechEngine>,
        translation: Option<Arc<dyn TranslationEngine>>,
    ) -> Result<Self, String> {
        let source = settings.audio.source;
        let host = cpal::default_host();
        let plan = capture_plan(source, cfg!(any(windows, target_os = "macos")))?;
        let (audio_sender, audio_receiver) = mpsc::sync_channel::<CapturedChunk>(64);
        let stop = Arc::new(AtomicBool::new(false));
        let mut streams = Vec::with_capacity(if matches!(plan, CapturePlan::Mixed) {
            2
        } else {
            1
        });

        match plan {
            CapturePlan::Single { devices, config } => {
                let device =
                    select_capture_device(&host, devices, settings.audio.device_id.as_deref())?;
                let stream = build_capture_stream(
                    &app,
                    &controller,
                    generation,
                    source,
                    CaptureChannel::from(source),
                    &device,
                    config,
                    audio_sender,
                )?;
                streams.push(stream);
            }
            CapturePlan::Mixed => {
                // `device_id` remains the microphone device selector for backward
                // compatibility. System audio always follows the OS default output.
                let microphone = select_capture_device(
                    &host,
                    DeviceCollection::Input,
                    settings.audio.device_id.as_deref(),
                )?;
                let system = select_capture_device(&host, DeviceCollection::Output, None)?;
                let microphone_stream = build_capture_stream(
                    &app,
                    &controller,
                    generation,
                    AudioSource::Mixed,
                    CaptureChannel::Microphone,
                    &microphone,
                    ConfigDirection::Input,
                    audio_sender.clone(),
                )?;
                let system_stream = build_capture_stream(
                    &app,
                    &controller,
                    generation,
                    AudioSource::Mixed,
                    CaptureChannel::System,
                    &system,
                    ConfigDirection::Output,
                    audio_sender,
                )?;
                streams.push(microphone_stream);
                streams.push(system_stream);
            }
        }

        for stream in &streams {
            stream
                .play()
                .map_err(|error| source_error(source, "capture開始", error))?;
        }

        let (utterance_sender, utterance_receiver) = latest_queue(INFERENCE_QUEUE_CAPACITY);
        let queue_depth = Arc::new(QueueDepth::default());
        let processor = spawn_processor(
            app.clone(),
            controller.clone(),
            generation,
            settings,
            audio_receiver,
            utterance_sender,
            queue_depth.clone(),
            stop.clone(),
        );
        let (translation_sender, translation_receiver) = translation
            .as_ref()
            .map(|_| latest_queue(INFERENCE_QUEUE_CAPACITY))
            .unzip();
        let speech_inference = spawn_speech_inference(
            app.clone(),
            controller.clone(),
            generation,
            utterance_receiver,
            translation_sender,
            queue_depth.clone(),
            stop.clone(),
            speech,
        );
        let translation_inference =
            translation
                .zip(translation_receiver)
                .map(|(translation, receiver)| {
                    spawn_translation_inference(
                        app,
                        controller,
                        generation,
                        receiver,
                        queue_depth,
                        stop.clone(),
                        translation,
                    )
                });
        Ok(Self {
            streams,
            stop,
            processor: Some(processor),
            speech_inference: Some(speech_inference),
            translation_inference,
        })
    }
}

impl Drop for AudioSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.streams.clear();
        if let Some(processor) = self.processor.take() {
            let _ = processor.join();
        }
        if let Some(inference) = self.speech_inference.take() {
            let _ = inference.join();
        }
        if let Some(inference) = self.translation_inference.take() {
            let _ = inference.join();
        }
    }
}

fn select_capture_device(
    host: &cpal::Host,
    collection: DeviceCollection,
    requested: Option<&str>,
) -> Result<cpal::Device, String> {
    if let Some(requested) = requested.filter(|value| !value.trim().is_empty()) {
        let requested = requested.trim();
        let devices = match collection {
            DeviceCollection::Input => host.input_devices(),
            DeviceCollection::Output => host.output_devices(),
        }
        .map_err(|error| format!("音声device一覧を取得できませんでした: {error}"))?;
        for device in devices {
            let id = device.id().map(|id| id.to_string()).unwrap_or_default();
            let name = device
                .description()
                .map(|description| description.name().to_owned())
                .unwrap_or_default();
            if matches_requested_device(&id, &name, requested) {
                return Ok(device);
            }
        }
        return Err(format!("指定された音声deviceが見つかりません: {requested}"));
    }
    match collection {
        DeviceCollection::Input => host.default_input_device(),
        DeviceCollection::Output => host.default_output_device(),
    }
    .ok_or_else(|| "既定の音声deviceが見つかりません".into())
}

fn list_audio_devices(
    host: &cpal::Host,
    collection: DeviceCollection,
) -> Result<Vec<AudioDeviceInfo>, String> {
    let default_device = match collection {
        DeviceCollection::Input => host.default_input_device(),
        DeviceCollection::Output => host.default_output_device(),
    };
    let default_id = default_device
        .as_ref()
        .and_then(|device| device.id().ok())
        .map(|id| id.to_string());
    let default_name = default_device.as_ref().and_then(|device| {
        device
            .description()
            .ok()
            .map(|description| description.name().to_owned())
    });
    let devices = match collection {
        DeviceCollection::Input => host.input_devices(),
        DeviceCollection::Output => host.output_devices(),
    }
    .map_err(|error| format!("音声device一覧を取得できませんでした: {error}"))?;

    let mut result = Vec::new();
    for device in devices {
        let id = device.id().map(|id| id.to_string()).unwrap_or_default();
        let name = device
            .description()
            .map(|description| description.name().to_owned())
            .unwrap_or_else(|_| id.clone());
        if id.is_empty() && name.is_empty() {
            continue;
        }
        let is_default = default_id.as_deref() == Some(id.as_str())
            || (default_id.is_none() && default_name.as_deref() == Some(name.as_str()));
        result.push(AudioDeviceInfo {
            id: if id.is_empty() { name.clone() } else { id },
            name,
            is_default,
        });
    }
    result.sort_by_key(|device| !device.is_default);
    Ok(result)
}

fn matches_requested_device(id: &str, name: &str, requested: &str) -> bool {
    id == requested || name == requested || name.eq_ignore_ascii_case(requested)
}

fn source_error(source: AudioSource, operation: &str, error: impl std::fmt::Display) -> String {
    match source {
        AudioSource::Microphone => format!("マイク{operation}に失敗しました: {error}"),
        AudioSource::System if cfg!(windows) => {
            format!("WASAPI loopbackの{operation}に失敗しました: {error}")
        }
        AudioSource::System if cfg!(target_os = "macos") => format!(
            "CoreAudio loopbackの{operation}に失敗しました。macOS 14.6以降とシステム音声収録権限が必要です: {error}"
        ),
        AudioSource::System => {
            format!("このOSではシステム音声loopbackを利用できません: {error}")
        }
        AudioSource::Mixed => {
            format!("マイク＋システム音声の{operation}に失敗しました: {error}")
        }
    }
}

fn build_capture_stream(
    app: &AppHandle<impl Runtime>,
    controller: &Arc<RuntimeController>,
    generation: u64,
    source: AudioSource,
    channel: CaptureChannel,
    device: &cpal::Device,
    direction: ConfigDirection,
    sender: SyncSender<CapturedChunk>,
) -> Result<Stream, String> {
    let supported = match direction {
        ConfigDirection::Input => device.default_input_config(),
        ConfigDirection::Output => device.default_output_config(),
    }
    .map_err(|error| source_error(source, "既定形式の取得", error))?;
    let sample_rate = supported.sample_rate();
    let channels = supported.channels() as usize;
    let config = supported.config();
    let error_app = app.clone();
    let error_controller = controller.clone();
    let error_callback = move |error| {
        error_controller.report_error(
            &error_app,
            generation,
            source_error(source, "stream実行", error),
        );
    };
    match supported.sample_format() {
        SampleFormat::I8 => build_stream::<i8, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::I16 => build_stream::<i16, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::I24 => build_stream::<cpal::I24, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::I32 => build_stream::<i32, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::I64 => build_stream::<i64, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::U8 => build_stream::<u8, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::U16 => build_stream::<u16, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::U24 => build_stream::<cpal::U24, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::U32 => build_stream::<u32, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::U64 => build_stream::<u64, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::F32 => build_stream::<f32, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        SampleFormat::F64 => build_stream::<f64, _>(
            device,
            &config,
            channels,
            sample_rate,
            channel,
            sender,
            error_callback,
        ),
        format => Err(format!("未対応のsample formatです: {format}")),
    }
    .map_err(|error| source_error(source, "stream構築", error))
}

fn build_stream<T, E>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    sample_rate: u32,
    channel: CaptureChannel,
    sender: SyncSender<CapturedChunk>,
    error_callback: E,
) -> Result<Stream, String>
where
    T: Sample + SizedSample + Send + 'static,
    f32: FromSample<T>,
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                let converted = data
                    .iter()
                    .map(|sample| f32::from_sample(*sample))
                    .collect::<Vec<_>>();
                let mono = mix_interleaved_to_mono(&converted, channels);
                let _ = sender.try_send(CapturedChunk {
                    channel,
                    sample_rate,
                    samples: mono,
                });
            },
            error_callback,
            None,
        )
        .map_err(|error| format!("音声キャプチャストリームを構築できませんでした: {error}"))
}

#[derive(Debug)]
struct ResamplingBuffer {
    source_rate: Option<u32>,
    resampler: Option<LinearResampler>,
    samples: VecDeque<f32>,
}

impl Default for ResamplingBuffer {
    fn default() -> Self {
        Self {
            source_rate: None,
            resampler: None,
            samples: VecDeque::new(),
        }
    }
}

impl ResamplingBuffer {
    fn push(&mut self, sample_rate: u32, samples: &[f32]) {
        if self.source_rate != Some(sample_rate) {
            self.source_rate = Some(sample_rate);
            self.resampler = Some(LinearResampler::new(sample_rate, 16_000));
            self.samples.clear();
        }
        if let Some(resampler) = self.resampler.as_mut() {
            self.samples.extend(resampler.push(samples));
        }
    }

    fn drain(&mut self, count: usize) -> Vec<f32> {
        self.samples.drain(..count).collect()
    }
}

#[derive(Debug, Default)]
struct AudioMixer {
    microphone: ResamplingBuffer,
    system: ResamplingBuffer,
}

impl AudioMixer {
    fn push(&mut self, chunk: CapturedChunk, mixed: bool) -> Vec<f32> {
        let buffer = match chunk.channel {
            CaptureChannel::Microphone => &mut self.microphone,
            CaptureChannel::System => &mut self.system,
        };
        buffer.push(chunk.sample_rate, &chunk.samples);

        if !mixed {
            return buffer.drain(buffer.samples.len());
        }

        const FRAME_SAMPLES: usize = 320;
        const MAX_BUFFER_SAMPLES: usize = 32_000;
        let ready = self.microphone.samples.len().min(self.system.samples.len()) / FRAME_SAMPLES
            * FRAME_SAMPLES;
        if ready == 0 {
            // Keep the two streams bounded if a device stops delivering data.
            for source in [&mut self.microphone, &mut self.system] {
                if source.samples.len() > MAX_BUFFER_SAMPLES {
                    let excess = source.samples.len() - MAX_BUFFER_SAMPLES;
                    source.samples.drain(..excess);
                }
            }
            return Vec::new();
        }

        let microphone = self.microphone.drain(ready);
        let system = self.system.drain(ready);
        microphone
            .into_iter()
            .zip(system)
            .map(|(microphone, system)| {
                // Preserve roughly the RMS level of one active source while leaving headroom
                // for the second source to be present at the same time.
                ((microphone + system) * std::f32::consts::FRAC_1_SQRT_2).clamp(-1.0, 1.0)
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_processor<R: Runtime>(
    app: AppHandle<R>,
    controller: Arc<RuntimeController>,
    generation: u64,
    settings: &AppSettings,
    receiver: Receiver<CapturedChunk>,
    utterance_sender: LatestQueueSender<Vec<f32>>,
    queue_depth: Arc<QueueDepth>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    let vad_settings = settings.audio.vad.clone();
    let pre_roll_ms = settings.audio.overlap_ms.min(1_000);
    let chunk_samples = (16_000_u64 * settings.audio.chunk_ms as u64 / 1_000) as usize;
    let show_partial = settings.subtitle.show_partial;
    let mixed = settings.audio.source == AudioSource::Mixed;
    thread::spawn(move || {
        let mut mixer = AudioMixer::default();
        let mut detector = EnergyVad::new(
            16_000,
            20,
            vad_settings.threshold,
            vad_settings.silence_ms,
            pre_roll_ms,
            30_000,
            250,
        );
        let mut pending = Vec::new();
        while !stop.load(Ordering::SeqCst) && controller.is_generation_current(generation) {
            let Ok(chunk) = receiver.recv_timeout(Duration::from_millis(100)) else {
                continue;
            };
            pending.extend(mixer.push(chunk, mixed));
            if !vad_settings.enabled {
                while pending.len() >= chunk_samples {
                    let audio = pending.drain(..chunk_samples).collect::<Vec<_>>();
                    if show_partial {
                        controller.publish_speaking(&app, generation, true);
                    }
                    controller.publish_speaking(&app, generation, false);
                    let pushed = utterance_sender.push_latest(audio);
                    queue_depth.set_speech(pushed.len);
                    controller.update_queue_depth(&app, generation, queue_depth.total());
                    if pushed.dropped > 0 {
                        controller.report_error(
                            &app,
                            generation,
                            format!(
                                "処理速度を超えたため古い発話を{}件破棄しました",
                                pushed.dropped
                            ),
                        );
                    }
                }
                continue;
            }
            while pending.len() >= 320 {
                let frame = pending.drain(..320).collect::<Vec<_>>();
                for event in detector.process_frame(&frame) {
                    match event {
                        VadEvent::SpeechStarted => {
                            if show_partial {
                                controller.publish_speaking(&app, generation, true);
                            }
                        }
                        VadEvent::SpeechEnded(Some(audio)) => {
                            controller.publish_speaking(&app, generation, false);
                            let pushed = utterance_sender.push_latest(audio);
                            queue_depth.set_speech(pushed.len);
                            controller.update_queue_depth(&app, generation, queue_depth.total());
                            if pushed.dropped > 0 {
                                controller.report_error(
                                    &app,
                                    generation,
                                    format!(
                                        "処理速度を超えたため古い発話を{}件破棄しました",
                                        pushed.dropped
                                    ),
                                );
                            }
                        }
                        VadEvent::SpeechEnded(None) => {
                            controller.publish_speaking(&app, generation, false);
                        }
                    }
                }
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_speech_inference<R: Runtime>(
    app: AppHandle<R>,
    controller: Arc<RuntimeController>,
    generation: u64,
    receiver: LatestQueueReceiver<Vec<f32>>,
    translation_sender: Option<LatestQueueSender<TranslationJob>>,
    queue_depth: Arc<QueueDepth>,
    stop: Arc<AtomicBool>,
    speech: Arc<dyn SpeechEngine>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut utterance_id = 0_u64;
        while !stop.load(Ordering::SeqCst) && controller.is_generation_current(generation) {
            let Ok(audio) = receiver.recv_timeout(Duration::from_millis(100)) else {
                continue;
            };
            queue_depth.set_speech(receiver.len());
            controller.update_queue_depth(&app, generation, queue_depth.total());
            utterance_id = utterance_id.saturating_add(1);
            let duration = audio.len() as f64 / 16_000.0;
            let stt_started = Instant::now();
            let transcript = match speech.transcribe(&audio, None) {
                Ok(result) => result,
                Err(error) => {
                    controller.report_error(
                        &app,
                        generation,
                        format!("音声認識に失敗しました: {error}"),
                    );
                    continue;
                }
            };
            if !controller.is_generation_current(generation) {
                break;
            }
            let stt_rtf = stt_started.elapsed().as_secs_f64() / duration.max(0.001);
            if !controller.publish_transcript_source(
                &app,
                generation,
                utterance_id,
                transcript.clone(),
                stt_rtf,
            ) {
                break;
            }
            let Some(sender) = translation_sender.as_ref() else {
                continue;
            };
            let pushed = sender.push_latest(TranslationJob {
                utterance_id,
                transcript,
                stt_rtf,
            });
            queue_depth.set_translation(pushed.len);
            controller.update_queue_depth(&app, generation, queue_depth.total());
            if pushed.dropped > 0 {
                controller.report_error(
                    &app,
                    generation,
                    format!(
                        "翻訳が追いつかないため古い発話を{}件破棄しました",
                        pushed.dropped
                    ),
                );
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_translation_inference<R: Runtime>(
    app: AppHandle<R>,
    controller: Arc<RuntimeController>,
    generation: u64,
    receiver: LatestQueueReceiver<TranslationJob>,
    queue_depth: Arc<QueueDepth>,
    stop: Arc<AtomicBool>,
    translation: Arc<dyn TranslationEngine>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        while !stop.load(Ordering::SeqCst) && controller.is_generation_current(generation) {
            let Ok(job) = receiver.recv_timeout(Duration::from_millis(100)) else {
                continue;
            };
            queue_depth.set_translation(receiver.len());
            controller.update_queue_depth(&app, generation, queue_depth.total());
            let translation_started = Instant::now();
            let translated = match &job.transcript.language {
                crate::domain::DetectedLanguage::Unknown => String::new(),
                language => match translation.translate(&job.transcript.text, language) {
                    Ok(text) => text,
                    Err(error) => {
                        controller.report_error(
                            &app,
                            generation,
                            format!("翻訳に失敗しました: {error}"),
                        );
                        String::new()
                    }
                },
            };
            let translation_ms = translation_started.elapsed().as_millis() as u64;
            controller.publish_translation(
                &app,
                generation,
                job.utterance_id,
                translated,
                job.stt_rtf,
                translation_ms,
            );
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_queue_drops_oldest_pending_item() {
        let (sender, receiver) = latest_queue(2);

        assert_eq!(
            sender.push_latest(1),
            QueuePushResult { len: 1, dropped: 0 }
        );
        assert_eq!(
            sender.push_latest(2),
            QueuePushResult { len: 2, dropped: 0 }
        );
        assert_eq!(
            sender.push_latest(3),
            QueuePushResult { len: 2, dropped: 1 }
        );

        assert_eq!(receiver.recv_timeout(Duration::from_millis(1)).unwrap(), 2);
        assert_eq!(receiver.recv_timeout(Duration::from_millis(1)).unwrap(), 3);
        assert_eq!(receiver.len(), 0);
    }

    #[test]
    fn queue_depth_tracks_speech_and_translation_queues() {
        let depth = QueueDepth::default();

        depth.set_speech(2);
        depth.set_translation(3);
        assert_eq!(depth.total(), 5);

        depth.set_speech(0);
        assert_eq!(depth.total(), 3);
    }

    #[test]
    fn microphone_plan_uses_input_devices_and_input_config() {
        let plan = capture_plan(AudioSource::Microphone, true).unwrap();
        assert_eq!(
            plan,
            CapturePlan::Single {
                devices: DeviceCollection::Input,
                config: ConfigDirection::Input,
            }
        );
    }

    #[test]
    fn system_plan_uses_output_devices_and_output_config() {
        let plan = capture_plan(AudioSource::System, true).unwrap();
        assert_eq!(
            plan,
            CapturePlan::Single {
                devices: DeviceCollection::Output,
                config: ConfigDirection::Output,
            }
        );
    }

    #[test]
    fn unsupported_platform_rejects_system_capture() {
        let error = capture_plan(AudioSource::System, false).unwrap_err();
        assert!(error.contains("WindowsとmacOS 14.6以降"));
    }

    #[test]
    fn mixed_capture_requires_a_loopback_capable_platform() {
        assert_eq!(
            capture_plan(AudioSource::Mixed, true).unwrap(),
            CapturePlan::Mixed
        );
        assert!(capture_plan(AudioSource::Mixed, false).is_err());
    }

    #[test]
    fn mixer_resamples_and_combines_both_sources() {
        let mut mixer = AudioMixer::default();
        let microphone = vec![1.0; 960];
        let system = vec![-1.0; 960];

        assert!(
            mixer
                .push(
                    CapturedChunk {
                        channel: CaptureChannel::Microphone,
                        sample_rate: 48_000,
                        samples: microphone,
                    },
                    true,
                )
                .is_empty()
        );
        let mixed = mixer.push(
            CapturedChunk {
                channel: CaptureChannel::System,
                sample_rate: 48_000,
                samples: system,
            },
            true,
        );

        assert_eq!(mixed.len(), 320);
        assert!(mixed.iter().all(|sample| sample.abs() < 0.0001));
    }

    #[test]
    fn mixer_passes_single_source_through_at_target_rate() {
        let mut mixer = AudioMixer::default();
        let output = mixer.push(
            CapturedChunk {
                channel: CaptureChannel::Microphone,
                sample_rate: 16_000,
                samples: vec![0.25; 320],
            },
            false,
        );

        assert_eq!(output, vec![0.25; 320]);
    }

    #[test]
    fn requested_device_matches_stable_id_or_name() {
        assert!(matches_requested_device(
            "stable-output-id",
            "Speakers",
            "stable-output-id"
        ));
        assert!(matches_requested_device(
            "stable-output-id",
            "Speakers",
            "speakers"
        ));
        assert!(!matches_requested_device(
            "stable-output-id",
            "Speakers",
            "Microphone"
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_system_errors_identify_wasapi_loopback() {
        let message = source_error(AudioSource::System, "capture開始", "test failure");
        assert!(message.contains("WASAPI loopback"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_system_errors_explain_version_and_permission() {
        let message = source_error(AudioSource::System, "capture開始", "test failure");
        assert!(message.contains("macOS 14.6以降"));
        assert!(message.contains("システム音声収録権限"));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "read-only smoke test for the current machine's default output device"]
    fn enumerate_default_windows_system_device_without_recording() {
        let host = cpal::default_host();
        let device = select_capture_device(&host, DeviceCollection::Output, None).unwrap();
        let config = device.default_output_config().unwrap();
        assert!(config.channels() > 0);
        assert!(config.sample_rate() > 0);
    }
}
