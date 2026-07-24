import { useEffect, useMemo, useRef, useState } from "react";
import type {
  AppSettings,
  AppSnapshot,
  AudioDeviceInfo,
  BackendCapability,
  BenchmarkResult,
  ParsedCommandError,
  PresetId,
  RuntimeStatus,
  SpeechBackend,
  SubtitleUpdate,
  TranslationBackend,
} from "./domain";
import {
  DEFAULT_SETTINGS,
  normalizeSpeechSettings,
  normalizeTranslationSettings,
  parseCommandError,
  PRESET_SETTINGS,
  SPEECH_MODELS,
  TRANSLATION_MODELS,
} from "./domain";
import {
  UI_LANGUAGE_STORAGE_KEY,
  getCopy,
  getLocalizedLabels,
  translateCapabilityReason,
  type UiLanguage,
} from "./i18n";
import { getTransport } from "./transport";

type AppView = "settings" | "overlay";

const SUBTITLE_HISTORY_LIMIT = 3;

const transport = getTransport();

function getView(search: string): AppView {
  return new URLSearchParams(search).get("view") === "overlay" ? "overlay" : "settings";
}

function formatMemory(megabytes: number | null, language: UiLanguage) {
  if (megabytes === null) return getCopy(language).sharedMemory;
  return `${(megabytes / 1024).toFixed(1)} GB`;
}

function replaceSettings<T extends Exclude<keyof AppSettings, "preset">>(
  settings: AppSettings,
  section: T,
  value: Partial<AppSettings[T]>,
): AppSettings {
  return { ...settings, preset: "custom", [section]: { ...settings[section], ...value } };
}

function StatusDot({ phase }: { phase: RuntimeStatus["phase"] }) {
  const active = phase === "running" || phase === "loading";
  return <span className={`status-dot ${active ? "status-dot--active" : ""}`} aria-hidden="true" />;
}

function hasSubtitleContent(subtitle: SubtitleUpdate) {
  return subtitle.committedSource.trim().length > 0 || subtitle.committedTranslation.trim().length > 0;
}

function mergeSubtitleHistory(history: SubtitleUpdate[], next: SubtitleUpdate) {
  if (history.length === 0 || history[history.length - 1].generationId !== next.generationId) {
    return hasSubtitleContent(next) ? [next] : [];
  }

  const latest = history[history.length - 1];
  if (next.committedSource !== latest.committedSource) {
    return [...history, next].slice(-SUBTITLE_HISTORY_LIMIT);
  }

  return [...history.slice(0, -1), next];
}

function OverlayView({ language }: { language: UiLanguage }) {
  const copy = getCopy(language);
  const [subtitle, setSubtitle] = useState<SubtitleUpdate | null>(null);
  const [subtitleHistory, setSubtitleHistory] = useState<SubtitleUpdate[]>([]);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [panelVisible, setPanelVisible] = useState(false);
  const hideTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const visibilityGenerationRef = useRef(0);
  const subtitleStackRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    const unlisteners: Array<() => void> = [];

    void transport.getAppSnapshot().then((snapshot) => {
      if (!cancelled) {
        setSubtitle(snapshot.subtitle);
        setSubtitleHistory(hasSubtitleContent(snapshot.subtitle) ? [snapshot.subtitle] : []);
        setRuntime(snapshot.runtime);
        setSettings(snapshot.settings);
      }
    });

    void transport.listen("subtitle-update", (next) => {
      setSubtitle(next);
      setSubtitleHistory((current) => mergeSubtitleHistory(current, next));
    }).then((unlisten) => unlisteners.push(unlisten));
    void transport.listen("runtime-status", setRuntime).then((unlisten) => unlisteners.push(unlisten));
    void transport.listen("app-snapshot", (snapshot) => setSettings(snapshot.settings)).then((unlisten) => unlisteners.push(unlisten));

    return () => {
      cancelled = true;
      unlisteners.forEach((unlisten) => unlisten());
    };
  }, []);

  useEffect(() => {
    if (hideTimerRef.current !== null) {
      clearTimeout(hideTimerRef.current);
      hideTimerRef.current = null;
    }
    const generation = ++visibilityGenerationRef.current;

    if (!settings.overlay.locked) {
      setPanelVisible(true);
      return;
    }
    if (!subtitle) {
      setPanelVisible(false);
      return;
    }

    setPanelVisible(true);
    if (subtitle.isSpeaking) return;

    hideTimerRef.current = setTimeout(() => {
      if (visibilityGenerationRef.current === generation) setPanelVisible(false);
      hideTimerRef.current = null;
    }, Math.max(0, settings.subtitle.holdMs));

    return () => {
      if (hideTimerRef.current !== null) {
        clearTimeout(hideTimerRef.current);
        hideTimerRef.current = null;
      }
    };
  }, [settings.overlay.locked, settings.subtitle.holdMs, subtitle]);

  useEffect(() => {
    const stack = subtitleStackRef.current;
    if (!stack) return;
    stack.scrollTop = stack.scrollHeight;
  }, [subtitleHistory]);

  const isListening = runtime?.phase === "running" || subtitle?.isSpeaking;
  const visibleHistory = subtitleHistory.length > 0 ? subtitleHistory : subtitle ? [subtitle] : [];

  return (
    <main className="app app--overlay" data-view="overlay">
      <section
        className={`overlay-shell ${settings.overlay.locked ? "overlay-shell--locked" : "overlay-shell--editable"} ${panelVisible ? "overlay-shell--visible" : "overlay-shell--hidden"}`}
        aria-label={copy.overlayAria}
        aria-hidden={!panelVisible}
        style={{
          "--panel-opacity": settings.subtitle.opacity,
          "--font-scale": settings.subtitle.fontScale,
        } as React.CSSProperties}
      >
        <header className="overlay-meta" {...(!settings.overlay.locked ? { "data-tauri-drag-region": true } : {})}>
          <span className="overlay-state">
            <StatusDot phase={isListening ? "running" : "idle"} />
            {isListening ? "LISTENING" : "READY"}
          </span>
          <span className="overlay-mode">{settings.overlay.locked ? (language === "ja" ? "ロック中・クリック透過" : "Locked · clicks pass through") : (language === "ja" ? "編集モード・ドラッグして移動" : "Edit mode · drag to move")}</span>
        </header>
        <div ref={subtitleStackRef} className="subtitle-stack" aria-live="polite" aria-atomic="false">
          {visibleHistory.length === 0 && (
            <div className="subtitle-entry subtitle-entry--latest">
              <p className="source-line" style={{ WebkitLineClamp: settings.subtitle.sourceLines }}>{copy.waitingForAudio}</p>
              <p className="translation-line" style={{ WebkitLineClamp: settings.subtitle.translationLines }}>{copy.translationAppearsHere}</p>
            </div>
          )}
          {visibleHistory.map((entry, index) => {
            const isLatest = index === visibleHistory.length - 1;
            return (
              <div className={`subtitle-entry ${isLatest ? "subtitle-entry--latest" : ""}`} key={`${entry.generationId}:${entry.sequence}:${index}`}>
                <p className="source-line" style={{ WebkitLineClamp: settings.subtitle.sourceLines }}>
                  <span>{entry.committedSource || (isLatest ? copy.waitingForAudio : "")}</span>
                  {isLatest && settings.subtitle.showPartial && entry.unstableSource && (
                    <span className="unstable-line">{entry.unstableSource}</span>
                  )}
                </p>
                {(entry.committedTranslation || isLatest) && (
                  <p className="translation-line" style={{ WebkitLineClamp: settings.subtitle.translationLines }}>
                    {entry.committedTranslation || copy.translationAppearsHere}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </main>
  );
}

function SelectField<T extends string>({
  label,
  value,
  options,
  onChange,
  disabled = false,
  disabledOptions = {},
  optionLabels = {},
  language,
}: {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (value: T) => void;
  disabled?: boolean;
  disabledOptions?: Partial<Record<T, string>>;
  optionLabels?: Partial<Record<T, string>>;
  language: UiLanguage;
}) {
  const copy = getCopy(language);
  const localizedLabels = getLocalizedLabels(language);
  const labelMap = {
    ...localizedLabels.presets,
    ...localizedLabels.speechBackend,
    ...localizedLabels.translationBackend,
    ...localizedLabels.device,
    ...localizedLabels.compute,
    ...localizedLabels.speechModel,
    ...localizedLabels.translationModel,
    ...copy.field,
  } as Record<string, string>;

  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value as T)} disabled={disabled}>
        {options.map((option) => (
          <option value={option} key={option} disabled={option in disabledOptions}>
            {optionLabels[option] ?? labelMap[option] ?? option}{option in disabledOptions ? ` — ${copy.notAvailableSuffix}` : ""}
          </option>
        ))}
      </select>
    </label>
  );
}

function capabilityStatus<T>(capability: BackendCapability<T> | undefined, language: UiLanguage) {
  const copy = getCopy(language);
  if (!capability) return { usable: false, label: copy.checking, reason: copy.capabilityChecking };
  if (capability.available && capability.implemented) {
    if (capability.reason?.includes("worker起動時")) {
      return { usable: true, label: copy.verifyAtRuntime, reason: translateCapabilityReason(capability.reason, language) };
    }
    return { usable: true, label: copy.available, reason: translateCapabilityReason(capability.reason, language) };
  }
  if (capability.available && !capability.implemented) {
    return { usable: false, label: copy.runtimeNotIntegrated, reason: translateCapabilityReason(capability.reason, language) ?? copy.runtimeNotIntegratedReason };
  }
  return { usable: false, label: copy.unavailable, reason: translateCapabilityReason(capability.reason, language) ?? copy.unavailableReason };
}

function speechDevices(backend: SpeechBackend): readonly string[] {
  return {
    mock: ["auto"],
    whisper_cpp_cpu: ["cpu"],
    whisper_cpp_metal: ["metal"],
    whisper_cpp_cuda: ["cuda:0"],
    openvino_npu: ["npu"],
    openvino_gpu: ["gpu"],
  }[backend];
}

function translationDevices(backend: TranslationBackend): readonly string[] {
  return {
    disabled: ["cpu"],
    mock: ["auto"],
    ctranslate2_cpu: ["cpu"],
    ctranslate2_cuda: ["cuda:0"],
  }[backend];
}

function speechComputeTypes(backend: SpeechBackend): readonly string[] {
  if (backend === "mock") return ["q5_1"];
  if (backend === "openvino_npu" || backend === "openvino_gpu") return ["int8"];
  return ["q5_1", "int8", "float16"];
}

function translationComputeTypes(backend: TranslationBackend): readonly string[] {
  if (backend === "ctranslate2_cpu") return ["int8", "float32"];
  if (backend === "ctranslate2_cuda") return ["float16", "int8"];
  return ["int8"];
}

function Toggle({ label, checked, onChange, description }: { label: string; checked: boolean; onChange: (checked: boolean) => void; description?: string }) {
  return (
    <label className="toggle-row">
      <span>
        <strong>{label}</strong>
        {description && <small>{description}</small>}
      </span>
      <span className={`toggle-control ${checked ? "toggle-control--on" : ""}`} aria-hidden="true">
        <span className="toggle-control__thumb" />
      </span>
      <input className="toggle-input" type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
    </label>
  );
}

function audioDeviceOptions(devices: AudioDeviceInfo[], selectedId: string | null) {
  const ids = devices.map((device) => device.id);
  return selectedId && !ids.includes(selectedId) ? [selectedId, ...ids] : ids;
}

function audioDeviceLabels(devices: AudioDeviceInfo[], copy: ReturnType<typeof getCopy>, selectedId: string | null) {
  const labels = Object.fromEntries(devices.map((device) => [
    device.id,
    device.isDefault ? `${device.name} (${copy.defaultDevice})` : device.name,
  ]));
  if (selectedId && !(selectedId in labels)) labels[selectedId] = selectedId;
  return labels;
}

function Metric({ label, value, tone = "default" }: { label: string; value: string; tone?: "default" | "good" }) {
  return (
    <div className={`metric metric--${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function LanguageToggle({ language, onChange }: { language: UiLanguage; onChange: (language: UiLanguage) => void }) {
  const copy = getCopy(language);
  return (
    <button className="language-toggle" type="button" onClick={() => onChange(language === "ja" ? "en" : "ja")} aria-label={copy.switchLanguageAria}>
      <span className={language === "ja" ? "language-toggle__active" : ""}>JA</span>
      <span aria-hidden="true">/</span>
      <span className={language === "en" ? "language-toggle__active" : ""}>EN</span>
    </button>
  );
}

function SettingsView({ language, onLanguageChange }: { language: UiLanguage; onLanguageChange: (language: UiLanguage) => void }) {
  const copy = getCopy(language);
  const labels = getLocalizedLabels(language);
  const [snapshot, setSnapshot] = useState<AppSnapshot | null>(null);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [isDirty, setIsDirty] = useState(false);
  const dirtyRef = useRef(false);
  const [runtime, setRuntime] = useState<RuntimeStatus>({
    phase: "idle",
    isRunning: false,
    generationId: 0,
    activeSpeechBackend: "mock",
    activeTranslationBackend: "mock",
    sttRtf: null,
    translationMs: null,
    queueDepth: 0,
    error: null,
  });
  const [benchmark, setBenchmark] = useState<BenchmarkResult | null>(null);
  const [notice, setNotice] = useState<string>("");
  const [commandError, setCommandError] = useState<ParsedCommandError | null>(null);
  const [busy, setBusy] = useState(false);
  const [activeSection, setActiveSection] = useState("overview");
  const [audioInputDevices, setAudioInputDevices] = useState<AudioDeviceInfo[]>([]);
  const [audioOutputDevices, setAudioOutputDevices] = useState<AudioDeviceInfo[]>([]);
  const [audioInputError, setAudioInputError] = useState(false);
  const [audioOutputError, setAudioOutputError] = useState(false);

  function setDirty(dirty: boolean) {
    dirtyRef.current = dirty;
    setIsDirty(dirty);
  }

  function updateDraft(updater: (current: AppSettings) => AppSettings) {
    setSettings(updater);
    setDirty(true);
  }

  useEffect(() => {
    let cancelled = false;
    const unlisteners: Array<() => void> = [];

    void transport.getAppSnapshot().then((next) => {
      if (!cancelled) {
        setSnapshot(next);
        setSettings(next.settings);
        setRuntime(next.runtime);
        setDirty(false);
      }
    });

    void transport.listen("runtime-status", setRuntime).then((unlisten) => unlisteners.push(unlisten));
    void transport.listen("app-snapshot", (next) => {
      setSnapshot(next);
      setRuntime(next.runtime);
      setSettings((current) => dirtyRef.current
        ? { ...current, overlay: next.settings.overlay }
        : next.settings);
    }).then((unlisten) => unlisteners.push(unlisten));

    return () => {
      cancelled = true;
      unlisteners.forEach((unlisten) => unlisten());
    };
  }, []);

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;

    const sections = ["overview", "performance", "audio", "subtitle", "diagnostics"]
      .map((id) => document.getElementById(id))
      .filter((section): section is HTMLElement => section !== null);
    if (sections.length === 0) return;

    const observer = new IntersectionObserver((entries) => {
      const visibleSection = entries
        .filter((entry) => entry.isIntersecting)
        .sort((left, right) => right.intersectionRatio - left.intersectionRatio)[0];
      if (visibleSection?.target instanceof HTMLElement) setActiveSection(visibleSection.target.id);
    }, { rootMargin: "-18% 0px -64% 0px", threshold: [0.1, 0.35, 0.7] });

    sections.forEach((section) => observer.observe(section));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    let cancelled = false;
    void transport.listAudioInputDevices()
      .then((devices) => {
        if (!cancelled) {
          setAudioInputDevices(devices);
          setAudioInputError(false);
        }
      })
      .catch(() => {
        if (!cancelled) setAudioInputError(true);
      });
    void transport.listAudioOutputDevices()
      .then((devices) => {
        if (!cancelled) {
          setAudioOutputDevices(devices);
          setAudioOutputError(false);
        }
      })
      .catch(() => {
        if (!cancelled) setAudioOutputError(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const speechBackends = snapshot?.capabilities.speechBackends.map(({ backend }) => backend)
    ?? (Object.keys(labels.speechBackend) as SpeechBackend[]);
  const translationBackends = snapshot?.capabilities.translationBackends.map(({ backend }) => backend)
    ?? (Object.keys(labels.translationBackend) as TranslationBackend[]);
  const selectedSpeechCapability = snapshot?.capabilities.speechBackends.find(({ backend }) => backend === settings.speech.backend);
  const selectedTranslationCapability = snapshot?.capabilities.translationBackends.find(({ backend }) => backend === settings.translation.backend);
  const speechStatus = capabilityStatus(selectedSpeechCapability, language);
  const translationStatus = capabilityStatus(selectedTranslationCapability, language);
  const disabledSpeechBackends = Object.fromEntries(
    snapshot?.capabilities.speechBackends
      .filter((capability) => !(capability.available && capability.implemented))
      .map((capability) => [capability.backend, capability.reason ?? "利用できません"]) ?? [],
  ) as Partial<Record<SpeechBackend, string>>;
  const disabledTranslationBackends = Object.fromEntries(
    snapshot?.capabilities.translationBackends
      .filter((capability) => !(capability.available && capability.implemented))
      .map((capability) => [capability.backend, capability.reason ?? "利用できません"]) ?? [],
  ) as Partial<Record<TranslationBackend, string>>;

  const hardwareSummary = useMemo(() => {
    if (!snapshot) return copy.detecting;
    const gpu = snapshot.hardware.gpus[0]?.name ?? copy.noGpuInfo;
    const npu = snapshot.hardware.npus[0]?.name ?? copy.noNpu;
    return `${gpu} · ${npu}`;
  }, [copy, snapshot]);

  const audioSourceLabel = {
    microphone: copy.field.microphone,
    system: copy.field.system,
    mixed: copy.field.mixed,
  }[settings.audio.source];
  const selectedAudioDeviceId = settings.audio.deviceId;
  const showsMicrophoneDevice = settings.audio.source === "microphone" || settings.audio.source === "mixed";
  const audioDevices = showsMicrophoneDevice ? audioInputDevices : audioOutputDevices;
  const audioDeviceLabel = showsMicrophoneDevice ? copy.microphoneDevice : copy.systemOutputDevice;
  const audioDeviceOptionsList = audioDeviceOptions(audioDevices, selectedAudioDeviceId);
  const audioDeviceOptionLabels = audioDeviceLabels(audioDevices, copy, selectedAudioDeviceId);
  const audioDeviceEmptyLabel = showsMicrophoneDevice
    ? (audioInputError ? copy.audioDeviceLoadError : copy.noMicrophones)
    : (audioOutputError ? copy.audioDeviceLoadError : copy.noSystemOutputs);

  function selectPreset(preset: PresetId) {
    if (preset === "custom") {
      updateDraft((current) => ({ ...current, preset }));
      return;
    }
    updateDraft(() => structuredClone(PRESET_SETTINGS[preset]));
  }

  async function withBusy(action: () => Promise<void>) {
    setBusy(true);
    setNotice("");
    setCommandError(null);
    try {
      await action();
    } catch (error) {
      setCommandError(parseCommandError(error));
    } finally {
      setBusy(false);
    }
  }

  async function toggleSession() {
    await withBusy(async () => {
      const next = runtime.isRunning ? await transport.stopSession() : await transport.startSession();
      setRuntime(next);
      setNotice(next.isRunning ? copy.sessionStarted : copy.sessionStopped);
    });
  }

  async function applySettings() {
    await withBusy(async () => {
      const next = await transport.applySettings(settings);
      setSnapshot(next);
      setSettings(next.settings);
      setRuntime(next.runtime);
      setDirty(false);
      setNotice(copy.applied);
    });
  }

  async function setOverlay(patch: Partial<AppSettings["overlay"]>) {
    const overlay = { ...settings.overlay, ...patch };
    setSettings((current) => ({ ...current, overlay }));
    await transport.setOverlayState(patch);
  }

  async function runBenchmark() {
    await withBusy(async () => {
      setBenchmark(await transport.runBenchmark(settings));
      setNotice(copy.benchmarkComplete);
    });
  }

  const isListening = runtime.isRunning;

  return (
    <main className="app app--settings" data-view="settings">
      <aside className="sidebar">
        <a href="#overview" className="brand" aria-label={copy.homeAria}>
          <span className="brand-mark" aria-hidden="true">L</span>
          <span><strong>Lingua</strong><small>Overlay</small></span>
        </a>
        <nav aria-label={copy.settingsNavAria}>
          <a href="#overview" aria-current={activeSection === "overview" ? "page" : undefined}>{copy.overview}</a>
          <a href="#performance" aria-current={activeSection === "performance" ? "page" : undefined}>{copy.performance}</a>
          <a href="#audio" aria-current={activeSection === "audio" ? "page" : undefined}>{copy.audio}</a>
          <a href="#subtitle" aria-current={activeSection === "subtitle" ? "page" : undefined}>{copy.subtitle}</a>
          <a href="#diagnostics" aria-current={activeSection === "diagnostics" ? "page" : undefined}>{copy.diagnostics}</a>
        </nav>
        <div className="sidebar-foot">
          <span className="runtime-pill"><StatusDot phase={runtime.phase} />{isListening ? copy.running : copy.idle}</span>
          <small>{copy.privacyNote}</small>
        </div>
      </aside>

      <div className="settings-content">
        <header className="topbar">
          <div>
            <span className="eyebrow">{copy.eyebrow}</span>
            <h1>{copy.title}</h1>
            <p className="topbar-summary"><StatusDot phase={isListening ? "running" : "idle"} />{isListening ? copy.summaryRunning : copy.summaryIdle}</p>
          </div>
          <div className="topbar-actions">
            <LanguageToggle language={language} onChange={onLanguageChange} />
            <button className="button button--ghost" onClick={() => void setOverlay({ visible: !settings.overlay.visible })}>
              {settings.overlay.visible ? copy.hideOverlay : copy.showOverlay}
            </button>
          </div>
        </header>

        {notice && <div className="notice" role="status">{notice}</div>}
        {commandError && (
          <div className="notice notice--error" role="alert">
            <strong>{commandError.message}</strong>
            {commandError.issues.length > 0 && (
              <ul>
                {commandError.issues.map((issue) => <li key={`${issue.field}:${issue.message}`}><code>{issue.field}</code>{language === "ja" ? "：" : ": "}{issue.message}</li>)}
              </ul>
            )}
          </div>
        )}

        <section className="overview-panel" id="overview" aria-labelledby="overview-heading">
          <div className="overview-summary">
            <div className="overview-heading-row">
              <div>
                <span className="section-kicker">{copy.overviewKicker}</span>
                <h2 id="overview-heading">{copy.currentSession}</h2>
              </div>
              <span className="session-chip"><StatusDot phase={isListening ? "running" : "idle"} />{isListening ? copy.running : copy.idle}</span>
            </div>
            <dl className="overview-stats">
              <div><dt>{copy.input}</dt><dd>{audioSourceLabel}</dd></div>
              <div><dt>{copy.speechRecognition}</dt><dd>{labels.speechBackend[settings.speech.backend]}</dd></div>
              <div><dt>{copy.translation}</dt><dd>{settings.translation.enabled ? labels.translationBackend[settings.translation.backend] : copy.disabled}</dd></div>
            </dl>
            <div className="hero-actions">
              <button className="button button--soft" onClick={() => void transport.injectDemoSubtitle()}>{copy.demoSubtitle}</button>
              <button className="text-button" onClick={() => void setOverlay({ locked: !settings.overlay.locked })}>
                {settings.overlay.locked ? copy.switchToEditMode : copy.lockPosition}
              </button>
            </div>
          </div>
          <div className="live-preview" aria-label={copy.previewAria}>
            <div className="preview-meta"><span><StatusDot phase={runtime.phase} />{isListening ? copy.listening : copy.preview}</span><span>{settings.overlay.locked ? copy.locked : copy.edit}</span></div>
            <p className="preview-source">I’ll send you the document tomorrow.<span> Please take a look…</span></p>
            <p className="preview-translation">{language === "ja" ? "明日、その資料を送ります。" : "I’ll send you the document tomorrow."}</p>
          </div>
        </section>

        <section className="section-block" id="performance" aria-labelledby="performance-heading">
          <div className="section-heading">
            <div><span className="section-kicker">{copy.performanceKicker}</span><h2 id="performance-heading">{copy.performance}</h2></div>
            <SelectField language={language} label={copy.preset} value={settings.preset} options={["auto", "m1_balanced", "intel_npu_balanced", "rtx_quality", "custom"]} optionLabels={labels.presets} onChange={selectPreset} />
          </div>

          <div className="hardware-strip">
            <div className="hardware-icon" aria-hidden="true">⌁</div>
            <div><span>{copy.detectedHardware}</span><strong>{snapshot?.hardware.cpuName ?? copy.checking}</strong><small>{hardwareSummary}</small></div>
            <div className="hardware-memory"><span>{copy.availableMemory}</span><strong>{snapshot ? formatMemory(snapshot.hardware.availableMemoryMb, language) : "—"}</strong></div>
          </div>

          <div className="config-grid">
            <article className="config-card">
              <header><span className="config-number">01</span><div><h3>{copy.sectionSpeech}</h3><p>{copy.speechToText}</p></div><span className="availability" title={speechStatus.reason ?? undefined}>{speechStatus.label}</span></header>
              {!speechStatus.usable && <p className="capability-reason">{speechStatus.reason}</p>}
              <div className="fields-grid">
                <SelectField language={language} label={copy.backend} value={settings.speech.backend} options={speechBackends} disabledOptions={disabledSpeechBackends} onChange={(backend) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { backend }) }))} />
                <SelectField language={language} label={copy.device} value={settings.speech.device} options={speechDevices(settings.speech.backend)} onChange={(device) => updateDraft((current) => replaceSettings(current, "speech", { device }))} />
                <SelectField language={language} label={copy.model} value={settings.speech.model} options={SPEECH_MODELS} onChange={(model) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { model }) }))} />
                {settings.speech.backend === "openvino_npu" || settings.speech.backend === "openvino_gpu" ? (
                  <label className="field">
                    <span>{copy.computeType}</span>
                    <select disabled value="model_defined"><option value="model_defined">{copy.modelDefined}</option></select>
                  </label>
                ) : (
                  <SelectField language={language} label={copy.computeType} value={settings.speech.computeType} options={speechComputeTypes(settings.speech.backend)} onChange={(computeType) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { computeType }) }))} />
                )}
              </div>
            </article>

            <article className="config-card">
              <header><span className="config-number">02</span><div><h3>{copy.sectionTranslation}</h3><p>{copy.machineTranslation}</p></div><span className="availability" title={translationStatus.reason ?? undefined}>{translationStatus.label}</span></header>
              {!translationStatus.usable && <p className="capability-reason">{translationStatus.reason}</p>}
              <Toggle label={copy.enableTranslation} checked={settings.translation.enabled} onChange={(enabled) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { enabled }) }))} />
              <div className="fields-grid">
                <SelectField language={language} label={copy.backend} value={settings.translation.backend} options={translationBackends} disabled={!settings.translation.enabled} disabledOptions={disabledTranslationBackends} onChange={(backend) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { backend }) }))} />
                <SelectField language={language} label={copy.device} value={settings.translation.device} options={translationDevices(settings.translation.backend)} disabled={!settings.translation.enabled} onChange={(device) => updateDraft((current) => replaceSettings(current, "translation", { device }))} />
                <SelectField language={language} label={copy.model} value={settings.translation.model} options={TRANSLATION_MODELS} disabled={!settings.translation.enabled} onChange={(model) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { model }) }))} />
                <SelectField language={language} label={copy.computeType} value={settings.translation.computeType} options={translationComputeTypes(settings.translation.backend)} disabled={!settings.translation.enabled} onChange={(computeType) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { computeType }) }))} />
              </div>
            </article>
          </div>

          <div className="apply-row">
            <div className="apply-row__inner">
              <p>{isDirty ? copy.unappliedChanges : copy.safeModelSwitch}</p>
              <button className={`button ${isListening ? "button--danger" : "button--soft"}`} onClick={() => void toggleSession()} disabled={busy}>
                <span className="button-icon" aria-hidden="true">{isListening ? "■" : "●"}</span>
                {isListening ? copy.stop : copy.start}
              </button>
              <button className="button button--soft" onClick={() => void runBenchmark()} disabled={busy}>{copy.benchmark}</button>
              <button className="button button--primary" onClick={() => void applySettings()} disabled={busy}>{copy.applyChanges}</button>
            </div>
          </div>
        </section>

        <div className="two-column">
          <section className="section-block compact-section" id="audio" aria-labelledby="audio-heading">
            <div className="section-heading"><div><span className="section-kicker">{copy.audioKicker}</span><h2 id="audio-heading">{copy.audio}</h2></div></div>
            <SelectField language={language} label={copy.inputSource} value={settings.audio.source} options={["system", "microphone", "mixed"]} onChange={(source) => updateDraft((current) => ({
              ...current,
              preset: "custom",
              audio: {
                ...current.audio,
                source,
                deviceId: current.audio.source === source ? current.audio.deviceId : null,
              },
            }))} />
            <SelectField
              language={language}
              label={audioDeviceLabel}
              value={selectedAudioDeviceId ?? ""}
              options={audioDeviceOptionsList.length > 0 ? ["", ...audioDeviceOptionsList] : [""]}
              optionLabels={{ "": audioDeviceOptionsList.length > 0 ? copy.defaultDevice : audioDeviceEmptyLabel, ...audioDeviceOptionLabels }}
              onChange={(deviceId) => updateDraft((current) => ({
                ...current,
                preset: "custom",
                audio: { ...current.audio, deviceId: deviceId || null },
              }))}
            />
            <Toggle label={copy.vad} description={copy.vadDescription} checked={settings.audio.vad.enabled} onChange={(enabled) => updateDraft((current) => ({ ...current, preset: "custom", audio: { ...current.audio, vad: { ...current.audio.vad, enabled } } }))} />
            <label className="range-field"><span><strong>{copy.speechEndWait}</strong><output>{settings.audio.vad.silenceMs} ms</output></span><input type="range" min="300" max="1200" step="100" value={settings.audio.vad.silenceMs} onChange={(event) => updateDraft((current) => ({ ...current, preset: "custom", audio: { ...current.audio, vad: { ...current.audio.vad, silenceMs: Number(event.target.value) } } }))} /></label>
          </section>

          <section className="section-block compact-section" id="subtitle" aria-labelledby="subtitle-heading">
            <div className="section-heading"><div><span className="section-kicker">{copy.subtitleKicker}</span><h2 id="subtitle-heading">{copy.subtitle}</h2></div></div>
            <SelectField language={language} label={copy.translationStartTiming} value={settings.subtitle.timing} options={["utterance_end"]} onChange={(timing) => updateDraft((current) => replaceSettings(current, "subtitle", { timing }))} />
            <Toggle label={copy.showRecognitionState} description={copy.recognitionStateDescription} checked={settings.subtitle.showPartial} onChange={(showPartial) => updateDraft((current) => replaceSettings(current, "subtitle", { showPartial }))} />
            <label className="range-field"><span><strong>{copy.backgroundOpacity}</strong><output>{Math.round(settings.subtitle.opacity * 100)}%</output></span><input type="range" min="0.35" max="0.9" step="0.05" value={settings.subtitle.opacity} onChange={(event) => updateDraft((current) => replaceSettings(current, "subtitle", { opacity: Number(event.target.value) }))} /></label>
          </section>
        </div>

        <section className="section-block diagnostics" id="diagnostics" aria-labelledby="diagnostics-heading">
          <div className="section-heading"><div><span className="section-kicker">{copy.diagnosticsKicker}</span><h2 id="diagnostics-heading">{copy.diagnostics}</h2></div><span className="runtime-pill"><StatusDot phase={runtime.phase} />{runtime.error ?? (runtime.isRunning ? copy.running : copy.normal)}</span></div>
          <div className="metrics-grid">
            <Metric label={copy.sttRtf} value={runtime.sttRtf?.toFixed(2) ?? benchmark?.sttRtf.toFixed(2) ?? "—"} tone="good" />
            <Metric label={copy.translationTime} value={runtime.translationMs !== null ? `${runtime.translationMs} ms` : benchmark ? `${benchmark.translationMs} ms` : "—"} />
            <Metric label={copy.estimatedLatency} value={benchmark ? `${(benchmark.totalMs / 1000).toFixed(1)} ${language === "ja" ? "秒" : "sec"}` : copy.unmeasured} />
            <Metric label={copy.processingQueue} value={`${runtime.queueDepth} ${copy.queueItems}`} tone="good" />
            <Metric label={copy.sttBackend} value={labels.speechBackend[runtime.activeSpeechBackend]} />
            <Metric label={copy.testType} value={benchmark ? (benchmark.simulated ? copy.simulation : copy.measured) : "—"} />
          </div>
        </section>
      </div>
    </main>
  );
}

export default function App() {
  const [language, setLanguage] = useState<UiLanguage>(() => {
    try {
      return window.localStorage.getItem(UI_LANGUAGE_STORAGE_KEY) === "en" ? "en" : "ja";
    } catch {
      return "ja";
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(UI_LANGUAGE_STORAGE_KEY, language);
    } catch {
      // Local storage can be unavailable in restricted WebViews.
    }
  }, [language]);

  return getView(window.location.search) === "overlay"
    ? <OverlayView language={language} />
    : <SettingsView language={language} onLanguageChange={setLanguage} />;
}
