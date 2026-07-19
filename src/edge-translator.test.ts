import { afterEach, describe, expect, it } from "vitest";
import { probeEdgeTranslator } from "./edge-translator";

const translatorKey = "Translator" as const;

afterEach(() => {
  delete (globalThis as Record<string, unknown>)[translatorKey];
});

describe("probeEdgeTranslator", () => {
  it("reports unsupported when the WebView does not expose Translator", async () => {
    await expect(probeEdgeTranslator()).resolves.toEqual({ status: "unsupported" });
  });

  it("checks both Japanese and English translation directions without creating a session", async () => {
    const availability = vi.fn(async ({ sourceLanguage, targetLanguage }: { sourceLanguage: string; targetLanguage: string }) => {
      return sourceLanguage === "ja" && targetLanguage === "en" ? "available" : "downloadable";
    });
    (globalThis as Record<string, unknown>)[translatorKey] = { availability };

    await expect(probeEdgeTranslator()).resolves.toEqual({
      status: "supported",
      japaneseToEnglish: "available",
      englishToJapanese: "downloadable",
    });
    expect(availability).toHaveBeenCalledTimes(2);
    expect(availability).toHaveBeenCalledWith({ sourceLanguage: "ja", targetLanguage: "en" });
    expect(availability).toHaveBeenCalledWith({ sourceLanguage: "en", targetLanguage: "ja" });
  });

  it("reports an availability query failure without throwing", async () => {
    (globalThis as Record<string, unknown>)[translatorKey] = {
      availability: async () => {
        throw new Error("runtime unavailable");
      },
    };

    await expect(probeEdgeTranslator()).resolves.toEqual({ status: "error" });
  });
});
