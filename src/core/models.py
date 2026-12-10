"""
Classifier loading + prediction. Same function names as production.

Production: fastText (miki_cls_v5.bin) + RoBERTa from the HF hub, OR-ensembled (recall-biased).
Demo:       if the model files / MODEL_ID are not available, a transparent rule-based stand-in is used,
            so the deterministic hot path still runs end-to-end without downloads.

This module is deliberately NOT agentic: it runs on every sentence that mentions Miki and must take milliseconds.
"""
from pathlib import Path
import logging
import re

log = logging.getLogger("miki_summarizer.models")

QUESTION_STARTERS = {
    "who", "what", "whats", "when", "where", "why", "how", "which", "is", "are", "do", "does", "did",
    "can", "could", "would", "should", "will", "was", "were", "has", "have",
}
# Imperatives addressed to Miki. Commands (stop/pause/leave) are "answerable" too: routes -> detect_signal
# only acts on a command when the classifier says the sentence is addressed to Miki (ans == 1).
IMPERATIVES = {
    "summarize", "summarise", "recap", "explain", "define", "tell", "give", "list", "remind", "catch",
    "introduce", "describe", "compare", "find", "check", "look", "help",
    "stop", "pause", "wait", "hold", "halt", "cancel", "leave", "drop", "exit", "quiet",
}
_WAKE = {"hey", "hi", "hello", "miki", "please", "so", "ok", "okay"}


class HeuristicAnswerabilityModel:
    """Stand-in for fastText / RoBERTa: is this Miki-sentence a request Miki should act on?"""

    kind = "heuristic"

    def predict(self, text: str) -> int:
        words = [w for w in re.findall(r"[a-z0-9']+", text.lower())]
        content = [w for w in words if w not in _WAKE]
        if not content:                       # just "hey miki" -> greet / introduce
            return 1
        if "?" in text:
            return 1
        return int(content[0] in QUESTION_STARTERS or content[0] in IMPERATIVES)


class HeuristicIntroModel:
    """Stand-in for miki_intro_fasttext: greeting / "introduce yourself" requests."""

    kind = "heuristic"
    _INTRO = re.compile(r"\b(introduce yourself|who are you|what can you do|what do you do|say hello|tell us about yourself)\b")

    def predict(self, text: str) -> int:
        t = text.lower().strip()
        content = [w for w in re.findall(r"[a-z']+", t) if w not in _WAKE]
        return int(not content or bool(self._INTRO.search(t)))


class _HeuristicTokenizer:
    kind = "heuristic"


def load_fasttext_model(model_path):
    if Path(model_path).exists():
        try:
            import fasttext  # type: ignore
            log.info("Loaded fastText model from %s", model_path)
            return fasttext.load_model(str(model_path))
        except Exception as exc:  # pragma: no cover - optional dependency
            log.warning("fastText unavailable (%s) -> heuristic classifier", exc)
    else:
        log.info("fastText model %s not found -> heuristic classifier", model_path)
    return HeuristicAnswerabilityModel()


def predict_with_fasttext(miki_cls_fasttext, text, return_probability=False):
    if isinstance(miki_cls_fasttext, (HeuristicAnswerabilityModel, HeuristicIntroModel)):
        label = miki_cls_fasttext.predict(text)
        return (label, 1.0) if return_probability else label

    labels, probs = miki_cls_fasttext.predict(text.replace("\n", " "))   # pragma: no cover - real model
    label = int(labels[0].endswith("1"))
    return (label, float(probs[0])) if return_probability else label


def load_model_from_hub(hub_model_name, hf_token=None, type="bert"):
    if hub_model_name:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore
            tokenizer = AutoTokenizer.from_pretrained(hub_model_name, token=hf_token)
            model = AutoModelForSequenceClassification.from_pretrained(hub_model_name, token=hf_token)
            model.eval()
            log.info("Loaded %s classifier %s", type, hub_model_name)
            return model, tokenizer
        except Exception as exc:  # pragma: no cover - optional dependency
            log.warning("Could not load %s (%s) -> heuristic classifier", hub_model_name, exc)
    return HeuristicAnswerabilityModel(), _HeuristicTokenizer()


def predict_with_mikibert(miki_cls_bert, miki_cls_bert_tokenizer, text):
    if isinstance(miki_cls_bert, HeuristicAnswerabilityModel):
        return miki_cls_bert.predict(text)

    import torch  # type: ignore  # pragma: no cover - real model
    inputs = miki_cls_bert_tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = miki_cls_bert(**inputs).logits
    return int(torch.argmax(logits, dim=-1).item())


miki_intro_fasttext = HeuristicIntroModel()
