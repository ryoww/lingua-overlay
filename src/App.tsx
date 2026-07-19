import { useEffect, useMemo, useRef, useState } from "react";
import type {
  AppSettings,
  AppSnapshot,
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
import { probeEdgeTranslator, type EdgeTranslatorProbe } from "./edge-translator";
import { getTransport } from "./transport";

type AppView = "settings" | "overlay";

const transport = getTransport();

const labels = {
  presets: {
    auto: "デモ（モデル不要・モック）",
    m1_balanced: "M1 Air・バランス",
    intel_npu_balanced: "Intel NPU・バランス（推奨）",
    intel_gpu_balanced: "Intel iGPU・バランス（⚠ driver依存でBSOD例あり）",
    rtx_quality: "RTX・高精度",
    custom: "カスタム",
  } satisfies Record<PresetId, string>,
  speechBackend: {
    mock: "モック（デモ）",
    whisper_cpp_metal: "whisper.cpp / Metal",
    openvino_npu: "OpenVINO / NPU",
    openvino_gpu: "OpenVINO / Intel GPU",
    whisper_cpp_cuda: "whisper.cpp / CUDA",
    whisper_cpp_cpu: "whisper.cpp / CPU",
  } satisfies Record<SpeechBackend, string>,
  translationBackend: {
    mock: "モック（デモ）",
    ctranslate2_cpu: "CTranslate2 / CPU",
    ctranslate2_cuda: "CTranslate2 / CUDA",
    disabled: "翻訳なし",
  } satisfies Record<TranslationBackend, string>,
  device: {
    auto: "自動",
    cpu: "CPU",
    metal: "Apple GPU (Metal)",
    npu: "NPU",
    gpu: "Intel GPU",
    "cuda:0": "NVIDIA GPU 0",
  } satisfies Record<string, string>,
  compute: {
    int8: "INT8",
    q5_1: "Q5_1",
    float16: "FP16",
    float32: "FP32",
  } satisfies Record<string, string>,
  speechModel: {
    "whisper-small": "Whisper small",
    "whisper-medium": "Whisper medium",
    "whisper-large-v3-turbo": "Whisper large-v3-turbo",
    "whisper-large-v3": "Whisper large-v3",
  } satisfies Record<string, string>,
  translationModel: {
    "nllb-200-distilled-600m": "NLLB-200 distilled 600M",
    "quickmt-ja-en": "QuickMT 日↔英（高速）",
  } satisfies Record<string, string>,
};

function getView(search: string): AppView {
  return new URLSearchParams(search).get("view") === "overlay" ? "overlay" : "settings";
}

function formatMemory(megabytes: number | null) {
  if (megabytes === null) return "共有メモリ";
  return `${(megabytes / 1024).toFixed(1)} GB`;
}

function formatEdgeTranslatorProbe(probe: EdgeTranslatorProbe | null) {
  if (probe === null) return "確認中";
  if (probe.status === "unsupported") return "未対応";
  if (probe.status === "error") return "確認失敗";
  return `日→英 ${probe.japaneseToEnglish} / 英→日 ${probe.englishToJapanese}`;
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

function OverlayView() {
  const [subtitle, setSubtitle] = useState<SubtitleUpdate | null>(null);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [panelVisible, setPanelVisible] = useState(false);
  const hideTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const visibilityGenerationRef = useRef(0);

  useEffect(() => {
    let cancelled = false;
    const unlisteners: Array<() => void> = [];

    void transport.getAppSnapshot().then((snapshot) => {
      if (!cancelled) {
        setSubtitle(snapshot.subtitle);
        setRuntime(snapshot.runtime);
        setSettings(snapshot.settings);
      }
    });

    void transport.listen("subtitle-update", setSubtitle).then((unlisten) => unlisteners.push(unlisten));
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

  const isListening = runtime?.phase === "running" || subtitle?.isSpeaking;

  return (
    <main className="app app--overlay" data-view="overlay">
      <section
        className={`overlay-shell ${settings.overlay.locked ? "overlay-shell--locked" : "overlay-shell--editable"} ${panelVisible ? "overlay-shell--visible" : "overlay-shell--hidden"}`}
        aria-label="字幕オーバーレイ"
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
          <span className="overlay-mode">{settings.overlay.locked ? "ロック中・クリック透過" : "編集モード・ドラッグして移動"}</span>
        </header>
        <div className="subtitle-stack" aria-live="polite" aria-atomic="true">
          <p className="source-line" style={{ WebkitLineClamp: settings.subtitle.sourceLines }}>
              <span>{subtitle?.committedSource || "音声を待っています"}</span>
              {settings.subtitle.showPartial && subtitle?.unstableSource && (
                <span className="unstable-line">{subtitle.unstableSource}</span>
              )}
          </p>
          <p className="translation-line" style={{ WebkitLineClamp: settings.subtitle.translationLines }}>
            {subtitle?.committedTranslation || "翻訳はここに表示されます"}
          </p>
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
}: {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (value: T) => void;
  disabled?: boolean;
  disabledOptions?: Partial<Record<T, string>>;
  optionLabels?: Partial<Record<T, string>>;
}) {
  const labelMap = {
    ...labels.presets,
    ...labels.speechBackend,
    ...labels.translationBackend,
    ...labels.device,
    ...labels.compute,
    ...labels.speechModel,
    ...labels.translationModel,
    microphone: "マイク",
    system: "システム音声",
    mixed: "システム音声＋マイク",
    utterance_end: "発話終了後",
  } as Record<string, string>;

  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value as T)} disabled={disabled}>
        {options.map((option) => (
          <option value={option} key={option} disabled={option in disabledOptions}>
            {optionLabels[option] ?? labelMap[option] ?? option}{option in disabledOptions ? " — 利用不可" : ""}
          </option>
        ))}
      </select>
    </label>
  );
}

function capabilityStatus<T>(capability: BackendCapability<T> | undefined) {
  if (!capability) return { usable: false, label: "確認中", reason: "利用可否を確認しています" };
  if (capability.available && capability.implemented) {
    if (capability.reason?.includes("worker起動時")) {
      return { usable: true, label: "要実行時検証", reason: capability.reason };
    }
    return { usable: true, label: "利用可能", reason: capability.reason };
  }
  if (capability.available && !capability.implemented) {
    return { usable: false, label: "ランタイム未統合", reason: capability.reason ?? "推論ランタイムがまだ統合されていません" };
  }
  return { usable: false, label: "利用不可", reason: capability.reason ?? "この端末では利用できません" };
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
      <input className="toggle-input" type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
    </label>
  );
}

function Metric({ label, value, tone = "default" }: { label: string; value: string; tone?: "default" | "good" }) {
  return (
    <div className={`metric metric--${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function SettingsView() {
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
  const [edgeTranslatorProbe, setEdgeTranslatorProbe] = useState<EdgeTranslatorProbe | null>(null);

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
    let cancelled = false;
    void probeEdgeTranslator().then((result) => {
      if (!cancelled) setEdgeTranslatorProbe(result);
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
  const speechStatus = capabilityStatus(selectedSpeechCapability);
  const translationStatus = capabilityStatus(selectedTranslationCapability);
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
    if (!snapshot) return "検出しています…";
    const gpu = snapshot.hardware.gpus[0]?.name ?? "GPU情報なし";
    const npu = snapshot.hardware.npus[0]?.name ?? "NPUなし";
    return `${gpu} · ${npu}`;
  }, [snapshot]);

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
      setNotice(next.isRunning ? "リアルタイム翻訳を開始しました" : "セッションを停止しました");
    });
  }

  async function applySettings() {
    await withBusy(async () => {
      const next = await transport.applySettings(settings);
      setSnapshot(next);
      setSettings(next.settings);
      setRuntime(next.runtime);
      setDirty(false);
      setNotice("設定を安全に適用しました");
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
      setNotice("構成テストが完了しました");
    });
  }

  const isListening = runtime.isRunning;

  return (
    <main className="app app--settings" data-view="settings">
      <aside className="sidebar">
        <a href="#overview" className="brand" aria-label="Lingua Overlay ホーム">
          <span className="brand-mark" aria-hidden="true">L</span>
          <span><strong>Lingua</strong><small>Overlay</small></span>
        </a>
        <nav aria-label="設定セクション">
          <a href="#overview">概要</a>
          <a href="#performance">AI・パフォーマンス</a>
          <a href="#audio">音声</a>
          <a href="#subtitle">字幕</a>
          <a href="#diagnostics">診断</a>
        </nav>
        <div className="sidebar-foot">
          <span className="runtime-pill"><StatusDot phase={runtime.phase} />{isListening ? "実行中" : "待機中"}</span>
          <small>ローカル処理・音声は外部送信されません</small>
        </div>
      </aside>

      <div className="settings-content">
        <header className="topbar">
          <div>
            <span className="eyebrow">REALTIME LOCAL TRANSLATION</span>
            <h1>リアルタイム翻訳</h1>
          </div>
          <div className="topbar-actions">
            <button className="button button--ghost" onClick={() => void setOverlay({ visible: !settings.overlay.visible })}>
              {settings.overlay.visible ? "オーバーレイを隠す" : "オーバーレイを表示"}
            </button>
            <button className={`button ${isListening ? "button--danger" : "button--primary"}`} onClick={() => void toggleSession()} disabled={busy}>
              <span className="button-icon" aria-hidden="true">{isListening ? "■" : "●"}</span>
              {isListening ? "停止" : "開始"}
            </button>
          </div>
        </header>

        {notice && <div className="notice" role="status">{notice}</div>}
        {commandError && (
          <div className="notice notice--error" role="alert">
            <strong>{commandError.message}</strong>
            {commandError.issues.length > 0 && (
              <ul>
                {commandError.issues.map((issue) => <li key={`${issue.field}:${issue.message}`}><code>{issue.field}</code>：{issue.message}</li>)}
              </ul>
            )}
          </div>
        )}

        <section className="hero-card" id="overview" aria-labelledby="overview-heading">
          <div>
            <span className="section-kicker">OVERVIEW</span>
            <h2 id="overview-heading">聞こえた言葉を、すぐそばに。</h2>
            <p>日本語と英語を自動判定し、原文と翻訳を読みやすいオーバーレイへ表示します。</p>
            <div className="hero-actions">
              <button className="button button--soft" onClick={() => void transport.injectDemoSubtitle()}>デモ字幕を表示</button>
              <button className="text-button" onClick={() => void setOverlay({ locked: !settings.overlay.locked })}>
                {settings.overlay.locked ? "編集モードに切り替え" : "位置をロック"}
              </button>
            </div>
          </div>
          <div className="live-preview" aria-label="字幕プレビュー">
            <div className="preview-meta"><span><StatusDot phase={runtime.phase} />{isListening ? "LISTENING" : "PREVIEW"}</span><span>{settings.overlay.locked ? "LOCKED" : "EDIT"}</span></div>
            <p className="preview-source">I’ll send you the document tomorrow.<span> Please take a look…</span></p>
            <p className="preview-translation">明日、その資料を送ります。</p>
          </div>
        </section>

        <section className="section-block" id="performance" aria-labelledby="performance-heading">
          <div className="section-heading">
            <div><span className="section-kicker">AI & PERFORMANCE</span><h2 id="performance-heading">AI・パフォーマンス</h2></div>
            <SelectField label="構成プリセット" value={settings.preset} options={["auto", "m1_balanced", "intel_npu_balanced", "rtx_quality", "custom"]} optionLabels={labels.presets} onChange={selectPreset} />
          </div>

          <div className="hardware-strip">
            <div className="hardware-icon" aria-hidden="true">⌁</div>
            <div><span>検出されたハードウェア</span><strong>{snapshot?.hardware.cpuName ?? "確認中"}</strong><small>{hardwareSummary}</small></div>
            <div className="hardware-memory"><span>使用可能メモリ</span><strong>{snapshot ? formatMemory(snapshot.hardware.availableMemoryMb) : "—"}</strong></div>
          </div>

          <div className="config-grid">
            <article className="config-card">
              <header><span className="config-number">01</span><div><h3>音声認識</h3><p>Speech to text</p></div><span className="availability" title={speechStatus.reason ?? undefined}>{speechStatus.label}</span></header>
              {!speechStatus.usable && <p className="capability-reason">{speechStatus.reason}</p>}
              <div className="fields-grid">
                <SelectField label="バックエンド" value={settings.speech.backend} options={speechBackends} disabledOptions={disabledSpeechBackends} onChange={(backend) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { backend }) }))} />
                <SelectField label="デバイス" value={settings.speech.device} options={speechDevices(settings.speech.backend)} onChange={(device) => updateDraft((current) => replaceSettings(current, "speech", { device }))} />
                <SelectField label="モデル" value={settings.speech.model} options={SPEECH_MODELS} onChange={(model) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { model }) }))} />
                {settings.speech.backend === "openvino_npu" || settings.speech.backend === "openvino_gpu" ? (
                  <label className="field">
                    <span>演算精度</span>
                    <select disabled value="model_defined"><option value="model_defined">変換済みモデルで決定</option></select>
                  </label>
                ) : (
                  <SelectField label="演算精度" value={settings.speech.computeType} options={speechComputeTypes(settings.speech.backend)} onChange={(computeType) => updateDraft((current) => ({ ...current, preset: "custom", speech: normalizeSpeechSettings(current.speech, { computeType }) }))} />
                )}
              </div>
            </article>

            <article className="config-card">
              <header><span className="config-number">02</span><div><h3>翻訳</h3><p>Machine translation</p></div><span className="availability" title={translationStatus.reason ?? undefined}>{translationStatus.label}</span></header>
              {!translationStatus.usable && <p className="capability-reason">{translationStatus.reason}</p>}
              <Toggle label="翻訳を有効にする" checked={settings.translation.enabled} onChange={(enabled) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { enabled }) }))} />
              <div className="fields-grid">
                <SelectField label="バックエンド" value={settings.translation.backend} options={translationBackends} disabled={!settings.translation.enabled} disabledOptions={disabledTranslationBackends} onChange={(backend) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { backend }) }))} />
                <SelectField label="デバイス" value={settings.translation.device} options={translationDevices(settings.translation.backend)} disabled={!settings.translation.enabled} onChange={(device) => updateDraft((current) => replaceSettings(current, "translation", { device }))} />
                <SelectField label="モデル" value={settings.translation.model} options={TRANSLATION_MODELS} disabled={!settings.translation.enabled} onChange={(model) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { model }) }))} />
                <SelectField label="演算精度" value={settings.translation.computeType} options={translationComputeTypes(settings.translation.backend)} disabled={!settings.translation.enabled} onChange={(computeType) => updateDraft((current) => ({ ...current, preset: "custom", translation: normalizeTranslationSettings(current.translation, { computeType }) }))} />
              </div>
            </article>
          </div>

          <div className="apply-row">
            <p>{isDirty ? "未適用の変更があります。" : "モデルの変更は発話終了後に安全に切り替わります。"}</p>
            <button className="button button--soft" onClick={() => void runBenchmark()} disabled={busy}>構成をテスト</button>
            <button className="button button--primary" onClick={() => void applySettings()} disabled={busy}>変更を適用</button>
          </div>
        </section>

        <div className="two-column">
          <section className="section-block compact-section" id="audio" aria-labelledby="audio-heading">
            <div className="section-heading"><div><span className="section-kicker">AUDIO</span><h2 id="audio-heading">音声</h2></div></div>
            <SelectField label="入力元" value={settings.audio.source} options={["system", "microphone", "mixed"]} disabledOptions={{ mixed: "混合入力は未実装です" }} onChange={(source) => updateDraft((current) => replaceSettings(current, "audio", { source }))} />
            <Toggle label="VAD（発話区間検出）" description="無音時の処理を止めて負荷を抑えます" checked={settings.audio.vad.enabled} onChange={(enabled) => updateDraft((current) => ({ ...current, preset: "custom", audio: { ...current.audio, vad: { ...current.audio.vad, enabled } } }))} />
            <label className="range-field"><span><strong>発話終了待ち</strong><output>{settings.audio.vad.silenceMs} ms</output></span><input type="range" min="300" max="1200" step="100" value={settings.audio.vad.silenceMs} onChange={(event) => updateDraft((current) => ({ ...current, preset: "custom", audio: { ...current.audio, vad: { ...current.audio.vad, silenceMs: Number(event.target.value) } } }))} /></label>
          </section>

          <section className="section-block compact-section" id="subtitle" aria-labelledby="subtitle-heading">
            <div className="section-heading"><div><span className="section-kicker">SUBTITLE</span><h2 id="subtitle-heading">字幕</h2></div></div>
            <SelectField label="翻訳開始タイミング" value={settings.subtitle.timing} options={["utterance_end"]} onChange={(timing) => updateDraft((current) => replaceSettings(current, "subtitle", { timing }))} />
            <Toggle label="発話中の認識状態を表示" description="実音声では「認識中…」を表示します。未確定文字列はモックデモのみです" checked={settings.subtitle.showPartial} onChange={(showPartial) => updateDraft((current) => replaceSettings(current, "subtitle", { showPartial }))} />
            <label className="range-field"><span><strong>背景の濃さ</strong><output>{Math.round(settings.subtitle.opacity * 100)}%</output></span><input type="range" min="0.35" max="0.9" step="0.05" value={settings.subtitle.opacity} onChange={(event) => updateDraft((current) => replaceSettings(current, "subtitle", { opacity: Number(event.target.value) }))} /></label>
          </section>
        </div>

        <section className="section-block diagnostics" id="diagnostics" aria-labelledby="diagnostics-heading">
          <div className="section-heading"><div><span className="section-kicker">DIAGNOSTICS</span><h2 id="diagnostics-heading">診断</h2></div><span className="runtime-pill"><StatusDot phase={runtime.phase} />{runtime.error ?? (runtime.isRunning ? "実行中" : "正常")}</span></div>
          <div className="metrics-grid">
            <Metric label="STT RTF" value={runtime.sttRtf?.toFixed(2) ?? benchmark?.sttRtf.toFixed(2) ?? "—"} tone="good" />
            <Metric label="Edge 翻訳 API" value={formatEdgeTranslatorProbe(edgeTranslatorProbe)} />
            <Metric label="翻訳時間" value={runtime.translationMs !== null ? `${runtime.translationMs} ms` : benchmark ? `${benchmark.translationMs} ms` : "—"} />
            <Metric label="推定総遅延" value={benchmark ? `${(benchmark.totalMs / 1000).toFixed(1)} 秒` : "未計測"} />
            <Metric label="処理キュー" value={`${runtime.queueDepth} 件`} tone="good" />
            <Metric label="STTバックエンド" value={labels.speechBackend[runtime.activeSpeechBackend]} />
            <Metric label="テスト種別" value={benchmark ? (benchmark.simulated ? "シミュレーション" : "実測") : "—"} />
          </div>
        </section>
      </div>
    </main>
  );
}

export default function App() {
  return getView(window.location.search) === "overlay" ? <OverlayView /> : <SettingsView />;
}
