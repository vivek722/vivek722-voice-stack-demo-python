import tempfile
import os
from faster_whisper import WhisperModel

class ASREngine:
    def __init__(self):
        self.model = WhisperModel("base", device="cpu")

    async def transcribe_upload(self, file, lang="en"):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Run Whisper model
        segments, _ = self.model.transcribe(tmp_path, language=lang)
        text = " ".join([segment.text for segment in segments])

        os.remove(tmp_path)
        return text
