export type EdgeTranslatorAvailability = "available" | "downloadable" | "downloading" | "unavailable";

export type EdgeTranslatorProbe =
  | { status: "unsupported" }
  | { status: "error" }
  | {
      status: "supported";
      japaneseToEnglish: EdgeTranslatorAvailability;
      englishToJapanese: EdgeTranslatorAvailability;
    };

type EdgeTranslatorApi = {
  availability(options: {
    sourceLanguage: string;
    targetLanguage: string;
  }): Promise<EdgeTranslatorAvailability>;
};

function getTranslatorApi(): EdgeTranslatorApi | null {
  const candidate = (globalThis as { Translator?: unknown }).Translator;
  if (
    candidate === null
    || typeof candidate !== "object"
    || !("availability" in candidate)
    || typeof candidate.availability !== "function"
  ) {
    return null;
  }
  return candidate as EdgeTranslatorApi;
}

/**
 * Checks WebView support without creating a session, downloading a model, or
 * translating user text.
 */
export async function probeEdgeTranslator(): Promise<EdgeTranslatorProbe> {
  const translator = getTranslatorApi();
  if (translator === null) return { status: "unsupported" };

  try {
    const [japaneseToEnglish, englishToJapanese] = await Promise.all([
      translator.availability({ sourceLanguage: "ja", targetLanguage: "en" }),
      translator.availability({ sourceLanguage: "en", targetLanguage: "ja" }),
    ]);
    return { status: "supported", japaneseToEnglish, englishToJapanese };
  } catch {
    return { status: "error" };
  }
}
