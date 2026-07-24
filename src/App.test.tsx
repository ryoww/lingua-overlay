import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, vi } from "vitest";
import App from "./App";
import { DEFAULT_SETTINGS, normalizeSpeechSettings, normalizeTranslationSettings } from "./domain";
import { UI_LANGUAGE_STORAGE_KEY } from "./i18n";
import { emitMockSubtitle, getTransport, resetMockTransport } from "./transport";

function endedSubtitle(sequence: number, committedSource = "The subtitle is final.") {
  return {
    committedSource,
    unstableSource: "",
    committedTranslation: "字幕が確定しました。",
    detectedLanguage: { kind: "non_japanese" as const, code: "en" },
    isSpeaking: false,
    generationId: 1,
    sequence,
  };
}

describe("App", () => {
  beforeEach(() => {
    resetMockTransport();
    window.localStorage.removeItem(UI_LANGUAGE_STORAGE_KEY);
    window.history.replaceState({}, "", "/");
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("設定画面に検出ハードウェアと主要操作を表示する", async () => {
    render(<App />);

    expect(screen.getByRole("heading", { name: "リアルタイム翻訳" })).toBeVisible();
    expect(await screen.findByText("Intel Core Ultra 7 155U")).toBeVisible();
    expect(screen.getByRole("button", { name: "開始" })).toBeEnabled();
    expect(screen.getByRole("option", { name: "デモ（モデル不要・モック）" })).toBeVisible();
    expect(screen.queryByText("自動（検出結果を使用）")).toBeNull();
  });

  it("入力元でシステム音声とマイクの混合を選択できる", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    const input = screen.getByLabelText("入力元");
    const mixed = within(input).getByRole("option", { name: "システム音声＋マイク" });
    expect(mixed).toBeEnabled();

    fireEvent.change(input, { target: { value: "mixed" } });

    expect(input).toHaveValue("mixed");
  });

  it("実際に利用できるマイク候補を選択できる", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    const microphone = screen.getByLabelText("マイクデバイス");
    expect(within(microphone).getByRole("option", { name: "既定のマイク (既定のデバイス)" })).toBeVisible();
    expect(within(microphone).getByRole("option", { name: "USB Microphone" })).toBeVisible();

    fireEvent.change(microphone, { target: { value: "mock-usb-microphone" } });
    expect(microphone).toHaveValue("mock-usb-microphone");
  });

  it("システム音声では出力デバイス候補を表示する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.change(screen.getByLabelText("入力元"), { target: { value: "system" } });

    const output = screen.getByLabelText("システム音声の出力先");
    expect(within(output).getByRole("option", { name: "既定のスピーカー (既定のデバイス)" })).toBeVisible();
    expect(within(output).getByRole("option", { name: "Headphones" })).toBeVisible();
  });

  it("UI言語を日本語と英語で切り替えて保存する", async () => {
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "英語に切り替え" }));

    expect(await screen.findByRole("heading", { name: "Realtime translation" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Switch to Japanese" })).toBeVisible();
    expect(window.localStorage.getItem(UI_LANGUAGE_STORAGE_KEY)).toBe("en");
  });

  it("RTXプリセットを選ぶとCUDA向けの構成を反映する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.change(screen.getByLabelText("構成プリセット"), { target: { value: "rtx_quality" } });

    const speechCard = screen.getByRole("heading", { name: "音声認識" }).closest("article");
    const translationCard = screen.getByRole("heading", { name: "翻訳" }).closest("article");
    expect(speechCard).not.toBeNull();
    expect(translationCard).not.toBeNull();
    expect(within(speechCard!).getByLabelText("バックエンド")).toHaveValue("whisper_cpp_cuda");
    expect(within(speechCard!).getByLabelText("モデル")).toHaveValue("whisper-large-v3-turbo");
    expect(within(translationCard!).getByLabelText("バックエンド")).toHaveValue("ctranslate2_cuda");
  });

  it("未統合backendを利用可能とせず選択肢を無効化する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.change(screen.getByLabelText("構成プリセット"), { target: { value: "intel_npu_balanced" } });

    const speechCard = screen.getByRole("heading", { name: "音声認識" }).closest("article");
    expect(speechCard).not.toBeNull();
    expect(within(speechCard!).getByText("ランタイム未統合")).toBeVisible();
    expect(within(speechCard!).getByText("推論workerの追加後に利用できます")).toBeVisible();
    expect(within(speechCard!).getByRole("option", { name: /OpenVINO \/ NPU/ })).toBeDisabled();
  });

  it("翻訳モデルには高品質NLLBと高速QuickMTを表示する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    const translationCard = screen.getByRole("heading", { name: "翻訳" }).closest("article");
    const modelSelect = within(translationCard!).getByLabelText("モデル");
    expect(within(modelSelect).getAllByRole("option")).toHaveLength(2);
    expect(within(modelSelect).getByRole("option", { name: "NLLB-200 distilled 600M" })).toBeVisible();
    expect(within(modelSelect).getByRole("option", { name: "QuickMT 日↔英（高速）" })).toBeVisible();
  });

  it("開始と停止で実行状態と操作ラベルを切り替える", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.click(screen.getByRole("button", { name: "開始" }));
    expect(await screen.findByRole("button", { name: "停止" })).toBeVisible();
    expect(screen.getAllByText("実行中").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("button", { name: "停止" }));
    expect(await screen.findByRole("button", { name: "開始" })).toBeVisible();
  });

  it("設定適用は検証と保存を担うapply_settingsだけを呼ぶ", async () => {
    const mockTransport = getTransport();
    const saveSpy = vi.spyOn(mockTransport, "saveSettings");
    const applySpy = vi.spyOn(mockTransport, "applySettings");
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.click(screen.getByRole("button", { name: "変更を適用" }));

    await waitFor(() => expect(applySpy).toHaveBeenCalledTimes(1));
    expect(saveSpy).not.toHaveBeenCalled();
    expect(await screen.findByText("設定を安全に適用しました")).toBeVisible();
  });

  it("Tauriの構造化エラーを項目別に表示する", async () => {
    const mockTransport = getTransport();
    vi.spyOn(mockTransport, "applySettings").mockRejectedValue({
      code: "validation_failed",
      message: "設定を適用できませんでした",
      issues: [
        { field: "speech.modelPath", message: "モデルが見つかりません" },
        { field: "translation.backend", message: "ランタイムが未統合です" },
      ],
    });
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    fireEvent.click(screen.getByRole("button", { name: "変更を適用" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("設定を適用できませんでした");
    expect(alert).toHaveTextContent("speech.modelPath：モデルが見つかりません");
    expect(alert).toHaveTextContent("translation.backend：ランタイムが未統合です");
    expect(screen.queryByText("設定を安全に適用しました")).toBeNull();
  });

  it("モデルとバックエンド変更に合わせて実行形式とmodelPathを正規化する", () => {
    const openvino = normalizeSpeechSettings(DEFAULT_SETTINGS.speech, {
      backend: "openvino_npu",
      model: "whisper-medium",
      computeType: "float16",
    });
    expect(openvino).toMatchObject({
      device: "npu",
      computeType: "int8",
      modelPath: "./model/whisper-medium-openvino",
    });

    const whisperCpp = normalizeSpeechSettings(openvino, {
      backend: "whisper_cpp_cuda",
      model: "whisper-large-v3-turbo",
    });
    expect(whisperCpp).toMatchObject({
      device: "cuda:0",
      computeType: "float16",
      modelPath: "./model/whisper/ggml-large-v3-turbo.bin",
    });

    const translation = normalizeTranslationSettings(DEFAULT_SETTINGS.translation, {
      backend: "ctranslate2_cpu",
    });
    expect(translation.modelPath).toBe("./model/nllb-200-distilled-600M-ct2");
  });

  it("ロック切り替えを設定画面のプレビューへ反映する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    expect(screen.getByText("LOCKED")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "編集モードに切り替え" }));

    await waitFor(() => expect(screen.getByText("EDIT")).toBeVisible());
    expect(screen.getByRole("button", { name: "位置をロック" })).toBeVisible();
  });

  it("編集中のsnapshot更新ではdraftを保ちoverlayだけ同期する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");
    const speechCard = screen.getByRole("heading", { name: "音声認識" }).closest("article");
    const modelSelect = within(speechCard!).getByLabelText("モデル");
    fireEvent.change(modelSelect, { target: { value: "whisper-medium" } });
    expect(modelSelect).toHaveValue("whisper-medium");
    expect(screen.getByText("未適用の変更があります。")).toBeVisible();

    const externalSettings = structuredClone(DEFAULT_SETTINGS);
    externalSettings.overlay.locked = false;
    await getTransport().applySettings(externalSettings);

    await waitFor(() => expect(screen.getByText("EDIT")).toBeVisible());
    expect(modelSelect).toHaveValue("whisper-medium");
  });

  it("字幕オーバーレイのモックデモに確定・未確定・翻訳テキストを表示する", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);

    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    expect(await within(overlay).findByText("I’ll send you the document tomorrow.")).toBeVisible();
    expect(within(overlay).getByText("[モックデモ] Please take a look when you have time.", { exact: false })).toHaveClass("unstable-line");
    expect(within(overlay).getByText("明日、その資料を送ります。お時間のあるときにご確認ください。")).toBeVisible();
    expect(within(overlay).getByText("LISTENING")).toBeVisible();
    expect(overlay.querySelector("[data-tauri-drag-region]")).toBeNull();
  });

  it("新しい字幕が来ても直前の字幕を履歴として残す", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);

    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    act(() => emitMockSubtitle(endedSubtitle(2, "最初の発話です。")));
    act(() => emitMockSubtitle(endedSubtitle(3, "次の発話です。")));

    expect(within(overlay).getByText("最初の発話です。")).toBeVisible();
    expect(within(overlay).getByText("次の発話です。")).toBeVisible();
    expect(within(overlay).getAllByText("字幕が確定しました。")).toHaveLength(2);
  });

  it("履歴が増えても字幕欄を最新位置へ追従させる", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);

    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    const stack = overlay.querySelector<HTMLElement>(".subtitle-stack");
    expect(stack).not.toBeNull();
    Object.defineProperty(stack!, "scrollHeight", { configurable: true, value: 900 });
    const scrollTop = vi.spyOn(stack!, "scrollTop", "set");

    act(() => emitMockSubtitle(endedSubtitle(2, "一つ目の発話")));
    act(() => emitMockSubtitle(endedSubtitle(3, "二つ目の発話")));

    expect(scrollTop).toHaveBeenCalledWith(900);
  });

  it("未実装の字幕タイミングを表示せず発話中状態の説明を表示する", async () => {
    render(<App />);
    await screen.findByText("Intel Core Ultra 7 155U");

    const timing = screen.getByLabelText("翻訳開始タイミング");
    expect(within(timing).getAllByRole("option")).toHaveLength(1);
    expect(timing).toHaveValue("utterance_end");
    expect(screen.getByText("発話中の認識状態を表示")).toBeVisible();
    expect(screen.getByText(/未確定文字列はモックデモのみ/)).toBeVisible();
  });

  it("構成テストはモックだけをシミュレーションし実バックエンドを拒否する", async () => {
    const transport = getTransport();
    const mockResult = await transport.runBenchmark(structuredClone(DEFAULT_SETTINGS));
    expect(mockResult).toMatchObject({ simulated: true, rating: "mock_only" });

    const realSettings = structuredClone(DEFAULT_SETTINGS);
    realSettings.speech.backend = "whisper_cpp_cpu";
    await expect(transport.runBenchmark(realSettings)).rejects.toMatchObject({
      code: "benchmark_audio_sample_required",
    });
  });

  it("編集モードの字幕オーバーレイに限定ドラッグ領域を追加する", async () => {
    await getTransport().setOverlayState({ locked: false });
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);

    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    const handle = overlay.querySelector(".overlay-meta");
    expect(handle).toHaveAttribute("data-tauri-drag-region", "true");
    expect(within(overlay).getByText("編集モード・ドラッグして移動")).toBeVisible();

    vi.useFakeTimers();
    act(() => emitMockSubtitle(endedSubtitle(2)));
    act(() => vi.advanceTimersByTime(20_000));
    expect(overlay).toHaveClass("overlay-shell--visible");
  });

  it("確定字幕をholdMs保持してからfade outし次の字幕で再表示する", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);
    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    vi.useFakeTimers();

    act(() => emitMockSubtitle(endedSubtitle(2)));
    act(() => vi.advanceTimersByTime(DEFAULT_SETTINGS.subtitle.holdMs - 1));
    expect(overlay).toHaveClass("overlay-shell--visible");

    act(() => vi.advanceTimersByTime(1));
    expect(overlay).toHaveClass("overlay-shell--hidden");
    expect(overlay).toHaveAttribute("aria-hidden", "true");

    act(() => emitMockSubtitle(endedSubtitle(3, "A new subtitle arrived.")));
    expect(overlay).toHaveClass("overlay-shell--visible");
  });

  it("連続字幕はhold timerを更新し古いtimerでは消えない", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);
    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    vi.useFakeTimers();

    act(() => emitMockSubtitle(endedSubtitle(2)));
    act(() => vi.advanceTimersByTime(3_000));
    act(() => emitMockSubtitle(endedSubtitle(3, "This subtitle resets the timer.")));
    act(() => vi.advanceTimersByTime(1_500));
    expect(overlay).toHaveClass("overlay-shell--visible");

    act(() => vi.advanceTimersByTime(2_499));
    expect(overlay).toHaveClass("overlay-shell--visible");
    act(() => vi.advanceTimersByTime(1));
    expect(overlay).toHaveClass("overlay-shell--hidden");
  });

  it("snapshotで更新されたholdMsを次のfade timerへ反映する", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    render(<App />);
    const overlay = await screen.findByRole("region", { name: "字幕オーバーレイ" });
    vi.useFakeTimers();

    act(() => emitMockSubtitle(endedSubtitle(2)));
    act(() => vi.advanceTimersByTime(500));
    const settings = structuredClone((await getTransport().getAppSnapshot()).settings);
    settings.subtitle.holdMs = 1_000;
    await act(async () => {
      await getTransport().applySettings(settings);
    });

    act(() => vi.advanceTimersByTime(999));
    expect(overlay).toHaveClass("overlay-shell--visible");
    act(() => vi.advanceTimersByTime(1));
    expect(overlay).toHaveClass("overlay-shell--hidden");
  });

  it("発話中はfade timerを作らずunmount時に保留timerを破棄する", async () => {
    window.history.replaceState({}, "", "/?view=overlay");
    const { unmount } = render(<App />);
    await screen.findByRole("region", { name: "字幕オーバーレイ" });
    vi.useFakeTimers();

    expect(vi.getTimerCount()).toBe(0);
    act(() => emitMockSubtitle(endedSubtitle(2)));
    expect(vi.getTimerCount()).toBe(1);

    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });
});
