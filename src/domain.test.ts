import { describe, expect, it } from "vitest";
import {
  DEFAULT_SETTINGS,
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
});
