from transformers import pipeline

LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "fr": "fra_Latn",
    "ar": "arb_Arab",
    "es": "spa_Latn"
}

class Translator:
    def __init__(self):
        # ✅ Use the multilingual translation model
        self.translator = pipeline("translation", model="facebook/nllb-200-distilled-600M")

    def translate_text(self, text: str, target_lang: str = "hi") -> str:
        """
        Translate text from English to the specified language.
        Supported short codes: en, hi, fr, ar, es.
        """
        src = LANG_MAP.get("en", "eng_Latn")  # English source
        tgt = LANG_MAP.get(target_lang, "hin_Deva")  # Hindi by default
        
        result = self.translator(text, src_lang=src, tgt_lang=tgt)
        return result[0]["translation_text"]
