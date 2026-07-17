from __future__ import annotations

from .errors import invalid_request

# NLLB codeを基準に、Whisper ISO 639-1、ISO 639-3、名称、casefold版を全てcanonical NLLBへ寄せる。
# 「日本語以外→日本語」の翻訳を成り立たせるため、NLLBが対応する主要言語を広めにカバーする。
_LANGUAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("jpn_Jpan", ("ja", "jp", "jpn", "japanese", "日本語")),
    ("eng_Latn", ("en", "eng", "english")),
    ("zho_Hans", ("zh", "zh_cn", "zh-cn", "zho", "chinese", "zho_hans")),
    ("zho_Hant", ("zh_tw", "zh-tw", "zh_hk", "zh-hk", "zho_hant")),
    ("kor_Hang", ("ko", "kor", "korean")),
    ("spa_Latn", ("es", "spa", "spanish")),
    ("fra_Latn", ("fr", "fra", "fre", "french")),
    ("deu_Latn", ("de", "ger", "deu", "german")),
    ("por_Latn", ("pt", "por", "portuguese")),
    ("rus_Cyrl", ("ru", "rus", "russian")),
    ("ita_Latn", ("it", "ita", "italian")),
    ("nld_Latn", ("nl", "nld", "dut", "dutch")),
    ("tur_Latn", ("tr", "tur", "turkish")),
    ("vie_Latn", ("vi", "vie", "vietnamese")),
    ("tha_Thai", ("th", "tha", "thai")),
    ("ind_Latn", ("id", "ind", "indonesian")),
    ("hin_Deva", ("hi", "hin", "hindi")),
    ("arb_Arab", ("ar", "ara", "arb", "arabic")),
    ("pol_Latn", ("pl", "pol", "polish")),
    ("swe_Latn", ("sv", "swe", "swedish")),
    ("fin_Latn", ("fi", "fin", "finnish")),
    ("dan_Latn", ("da", "dan", "danish")),
    ("nob_Latn", ("no", "nb", "nob", "norwegian")),
    ("nno_Latn", ("nn", "nno")),
    ("ukr_Cyrl", ("uk", "ukr", "ukrainian")),
    ("ces_Latn", ("cs", "ces", "cze", "czech")),
    ("ell_Grek", ("el", "ell", "gre", "greek")),
    ("heb_Hebr", ("he", "iw", "heb", "hebrew")),
    ("ron_Latn", ("ro", "ron", "rum", "romanian")),
    ("hun_Latn", ("hu", "hun", "hungarian")),
    ("zsm_Latn", ("ms", "zsm", "malay")),
    ("tam_Taml", ("ta", "tam", "tamil")),
    ("pes_Arab", ("fa", "per", "fas", "pes", "persian", "farsi")),
    ("urd_Arab", ("ur", "urd", "urdu")),
    ("ben_Beng", ("bn", "ben", "bengali")),
    ("tgl_Latn", ("tl", "tgl", "tagalog", "filipino")),
    ("cat_Latn", ("ca", "cat", "catalan")),
)


def _build_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for canonical, extras in _LANGUAGES:
        aliases[canonical.casefold()] = canonical
        for alias in extras:
            aliases[alias.casefold()] = canonical
    return aliases


_ALIASES = _build_aliases()

# NLLB canonical → Whisperが受け取る2文字ISOコード (transcribeの言語ヒント用)
_WHISPER_CODES = {
    "jpn_Jpan": "ja",
    "eng_Latn": "en",
    "zho_Hans": "zh",
    "zho_Hant": "zh",
    "kor_Hang": "ko",
    "spa_Latn": "es",
    "fra_Latn": "fr",
    "deu_Latn": "de",
    "por_Latn": "pt",
    "rus_Cyrl": "ru",
    "ita_Latn": "it",
    "nld_Latn": "nl",
    "tur_Latn": "tr",
    "vie_Latn": "vi",
    "tha_Thai": "th",
    "ind_Latn": "id",
    "hin_Deva": "hi",
    "arb_Arab": "ar",
    "pol_Latn": "pl",
    "swe_Latn": "sv",
    "fin_Latn": "fi",
    "dan_Latn": "da",
    "nob_Latn": "no",
    "nno_Latn": "nn",
    "ukr_Cyrl": "uk",
    "ces_Latn": "cs",
    "ell_Grek": "el",
    "heb_Hebr": "he",
    "ron_Latn": "ro",
    "hun_Latn": "hu",
    "zsm_Latn": "ms",
    "tam_Taml": "ta",
    "pes_Arab": "fa",
    "urd_Arab": "ur",
    "ben_Beng": "bn",
    "tgl_Latn": "tl",
    "cat_Latn": "ca",
}


def normalize_language(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise invalid_request(f"{field}には言語コードを指定してください。")
    canonical = _ALIASES.get(value.strip().casefold())
    if canonical is None:
        raise invalid_request(
            f"{field}で未対応の言語が指定されました。",
            {
                "field": field,
                "value": value,
                "supported": sorted({code for code, _ in _LANGUAGES}),
            },
        )
    return canonical


def optional_whisper_language(value: object) -> str | None:
    if value is None:
        return None
    return _WHISPER_CODES[normalize_language(value, field="language")]


def whisper_token(language: str | None) -> str | None:
    return None if language is None else f"<|{language}|>"
