import { describe, expect, it } from "vitest";
import {
  DEFAULT_SETTINGS,
  PRESET_SETTINGS,
  normalizeSpeechSettings,
  normalizeTranslationSettings,
} from "./domain";

describe("settings normalization", () => {
  it("mock STTへ戻したときRustの既定契約と同じ設定へ戻す", () => {
    const cuda = normalizeSpeechSettings(DEFAULT_SETTINGS.speech, {
      backend: "whisper_cpp_cuda",
    });

    const mock = normalizeSpeechSettings(cuda, { backend: "mock" });

    expect(mock.device).toBe("auto");
    expect(mock.computeType).toBe("q5_1");
  });

  it("disabled翻訳を再び有効にすると操作可能なmockへ戻す", () => {
    const disabled = normalizeTranslationSettings(DEFAULT_SETTINGS.translation, {
      backend: "disabled",
    });

    const enabled = normalizeTranslationSettings(disabled, { enabled: true });

    expect(enabled.enabled).toBe(true);
    expect(enabled.backend).toBe("mock");
    expect(enabled.device).toBe("auto");
    expect(enabled.computeType).toBe("int8");
  });

  it("旧OPUS-MT設定は高品質なNLLBへ戻す", () => {
    const normalized = normalizeTranslationSettings(DEFAULT_SETTINGS.translation, {
      model: "opus-mt-ja-en",
    });

    expect(normalized.model).toBe("nllb-200-distilled-600m");
    expect(normalized.modelPath).toBe("./model/nllb-200-distilled-600M-ct2");
  });

  it("QuickMTを選ぶと日英双方向モデルのルートへ切り替える", () => {
    const quickmt = normalizeTranslationSettings(DEFAULT_SETTINGS.translation, {
      model: "quickmt-ja-en",
    });

    expect(quickmt.modelPath).toBe("./model/quickmt-ja-en-ct2");
  });

  it("Intel系プリセットは低遅延のQuickMTを翻訳既定にする", () => {
    for (const preset of ["intel_npu_balanced", "intel_gpu_balanced"] as const) {
      expect(PRESET_SETTINGS[preset].translation.model).toBe("quickmt-ja-en");
      expect(PRESET_SETTINGS[preset].translation.modelPath).toBe("./model/quickmt-ja-en-ct2");
    }
  });
});
