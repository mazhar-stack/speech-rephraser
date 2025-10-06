# utils.py (replace your current file with this)

import json
import wave
from pathlib import Path
import threading

# Lazy globals
_vosk_model = None
_toxic_classifier = None
_rephrase_tokenizer = None
_rephrase_model = None

BASE_DIR = Path(__file__).parent.resolve()
VOSK_MODEL_PATH = BASE_DIR / "vosk-model-small-en-us-0.15"
_LOAD_LOCK = threading.Lock()

# -----------------------------
# Public init (idempotent)
# -----------------------------
def init_models():
    """
    Attempt to preload all models. Safe to call repeatedly.
    If one loader fails this function will raise the underlying error.
    """
    with _LOAD_LOCK:
        load_vosk()
        load_toxicity()
        load_rephraser()

# -----------------------------
# Loaders (lazy)
# -----------------------------
def load_vosk():
    global _vosk_model
    if _vosk_model is not None:
        return
    # ensure folder exists before trying to load
    if not VOSK_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Vosk model folder not found at: {VOSK_MODEL_PATH}\n"
            "Download 'vosk-model-small-en-us-0.15' and place it there."
        )
    from vosk import Model
    print("➡️ Loading Vosk model from", VOSK_MODEL_PATH)
    _vosk_model = Model(str(VOSK_MODEL_PATH))
    print("✅ Vosk ready.")

def load_toxicity():
    global _toxic_classifier
    if _toxic_classifier is not None:
        return
    from transformers import pipeline
    print("➡️ Loading toxicity classifier (CPU)...")
    # device=-1 forces CPU; keeps memory usage predictable
    _toxic_classifier = pipeline("text-classification", model="unitary/toxic-bert", device=-1)
    print("✅ Toxicity ready.")

def load_rephraser():
    global _rephrase_tokenizer, _rephrase_model
    if _rephrase_model is not None:
        return
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    print("➡️ Loading paraphraser (t5-small, CPU)...")
    _rephrase_tokenizer = AutoTokenizer.from_pretrained("t5-small")
    _rephrase_model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    # put model on CPU explicitly
    try:
        _rephrase_model.to("cpu")
    except Exception:
        pass
    print("✅ Paraphraser ready.")

# -----------------------------
# Pipeline functions
# -----------------------------
def transcribe_audio(file_path: str):
    """
    Transcribe audio using Vosk. This will lazy-load Vosk if needed.
    Raises RuntimeError with a helpful message if Vosk isn't available.
    """
    try:
        load_vosk()
    except Exception as e:
        # raise a runtime error that the UI can catch and display
        raise RuntimeError(f"Vosk model unavailable: {e}")

    from vosk import KaldiRecognizer

    try:
        wf = wave.open(file_path, "rb")
    except wave.Error as e:
        raise ValueError(f"Invalid WAV file: {e}")

    rec = KaldiRecognizer(_vosk_model, wf.getframerate())
    parts = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            parts.append(res.get("text", ""))
    final_res = json.loads(rec.FinalResult())
    parts.append(final_res.get("text", ""))
    full = " ".join([p for p in parts if p]).strip()
    return full

def check_toxicity(text: str):
    """
    Return a dict of labels -> score. Lazy-loads the toxicity pipeline if necessary.
    """
    try:
        load_toxicity()
    except Exception as e:
        raise RuntimeError(f"Toxicity model unavailable: {e}")

    outputs = _toxic_classifier(text, return_all_scores=True)
    # outputs[0] is a list of dicts: {'label': 'TOXIC', 'score': 0.9}
    return {o['label']: round(o['score'], 3) for o in outputs[0]}

def rephrase_text(text: str, num_return_sequences=2, max_length=48):
    """
    Generate paraphrases using t5-small.
    If an out-of-memory/runtime error happens, returns a helpful message in a list.
    """
    try:
        load_rephraser()
    except Exception as e:
        raise RuntimeError(f"Paraphraser unavailable: {e}")

    try:
        inputs = _rephrase_tokenizer(
            f"paraphrase: {text}",
            return_tensors="pt",
            truncation=True,
            max_length=128
        )
        with torch_no_grad_if_available():
            outputs = _rephrase_model.generate(
                inputs["input_ids"],
                max_length=max_length,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.9,
            )
        results = [_rephrase_tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
        # dedupe very similar outputs
        unique = []
        for r in results:
            if r not in unique:
                unique.append(r)
        return unique
    except Exception as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda out of memory" in msg:
            return ["⚠️ Not enough memory to rephrase. Try shorter text or use a smaller model."]
        # for any other runtime issue propagate as a friendly runtime error
        raise RuntimeError(f"Paraphrasing failed: {e}")

# helper context: avoid import error if torch isn't used elsewhere
def torch_no_grad_if_available():
    try:
        import torch
        return torch.no_grad()
    except Exception:
        # dummy context manager
        from contextlib import nullcontext
        return nullcontext()



