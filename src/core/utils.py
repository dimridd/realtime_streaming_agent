"""
Hot-path utilities. Same functions, same call order as production. What changed and what did not:

UNCHANGED - plain deterministic code, runs on every token, must stay in milliseconds:
    process_request_payload      payload -> (is_interrupted, tokens, tenant, meeting, ...)
    process_tokens_and_summarize token loop: barge-in check -> sentence -> wake word -> classifier -> command
    TokenStreamProcessor         sentence buffering + Miki detection + fastText | RoBERTa (recall-biased OR)
    MikiVariantDetector          exact variants / Soundex + Jaro-Winkler / regex, "mike" excluded
    detect_signal                "Miki, pause" / "Miki, leave"  -> Redis STOP
    initiate_recovery_flag       transcript recovery after a pod restart

CHANGED - handle_new_request:
    before: build one prompt -> stream_response -> (commented-out) score-parsing fallbacks
            generate_from_source / generate_from_tavily
    now   : runs the LangGraph answer graph (src/agents/answer_graph.py):
            route -> retrieve -> grade -> fallback to the next source -> generate -> persist
            and relays what the graph streams onto the same WebSocket messages (active / interrupted / idle).
    stream_response, generate_from_source and generate_from_tavily are therefore gone: they are graph nodes now.
"""
# fastapi imports
from fastapi import WebSocket, WebSocketDisconnect

# local imports
from src.core.models import predict_with_fasttext, predict_with_mikibert
from src.core.globals import transcript_cache, enter_streaming, meeting_intents, redis_client
from src.core.logger import MikiSummarizerLogger
from src.core.instrumentation import timed
from src.config import confy

# python imports
from typing import Tuple, List, Dict, Set, Optional, Any
from rapidfuzz.distance import JaroWinkler
from collections import deque
from itertools import groupby
from rapidfuzz import fuzz
from pathlib import Path
import asyncio
import string
import time
import re
import os

logger = MikiSummarizerLogger(name=__name__, log_level=confy.log_level)


# =========================================================== text processing ===
class RemovePunctuation:
    """class to remove the corresponding punctuation from the list of punctuations"""

    def __init__(self):
        self.punctuation = string.punctuation

    def __call__(self, punctuations):
        if type(punctuations) == str:
            punctuations = list(punctuations)
        for punctuation in punctuations:
            self.punctuation = self.punctuation.translate(str.maketrans('', '', punctuation))
        return self.punctuation


class ProcessText:
    def __init__(self, remove_punctuation, stop_words=None):
        self.stop_words = set(stop_words) if stop_words else set()
        self.remove_punctuation = remove_punctuation

    @staticmethod
    def lower_casing(text):
        return text.lower()

    @staticmethod
    def tokenization(text):
        return text.split(" ")

    @staticmethod
    def remove_salutations(text):
        text = text.replace('(huf)', '').replace('(HUF)', '')
        salutations = ['mrs ', 'smt ', 'shri ', 'shree ', 'mr ', 'm/s ', 's/o ', 'd/o ', 'h/o ', 'w/o ',
                       'mrs. ', 'smt. ', 'shri. ', 'shree. ', 'mr. ', 'm/s. ', 's/o. ', 'd/o. ', 'h/o. ', 'w/o. ']
        for salutation in salutations:
            text = text.replace(salutation, '')
        return text

    def remove_punctuation_text(self, text):
        res = re.findall(r'\w+|[^\s\w]+', text)
        name = []
        for word in res:
            clean_word = word.translate(str.maketrans('', '', self.remove_punctuation("")))
            if clean_word != "":
                name.append(clean_word)
        return " ".join(name)

    def remove_stopwords(self, tokens):
        return [word for word in tokens if word not in self.stop_words]

    def __call__(self, text):
        text_lower = self.lower_casing(text)
        rm_salutations = self.remove_salutations(text_lower)
        rm_punctuation = self.remove_punctuation_text(rm_salutations)
        text_tokens = self.tokenization(rm_punctuation)
        clean_text = self.remove_stopwords(text_tokens)
        return " ".join([i[0] for i in groupby(clean_text)])


def normalize_greeting(text: str) -> str:
    """Replace greeting variants (hi, hello, hey, hii, heyy, etc.) with standardized 'hey'."""
    return re.compile(r'^(hi+|hello+|he+y+)\b', re.IGNORECASE).sub("hey", text).strip()


# =============================================================== wake word ===
class MikiVariantDetector:

    def __init__(self, phonetic_threshold: float = 0.8, lexical_threshold: float = 0.8,
                 min_length: int = 3, max_length: int = 8):
        self.phonetic_threshold = phonetic_threshold
        self.lexical_threshold = lexical_threshold
        self.min_length = min_length
        self.max_length = max_length
        self.exact_variants = self._build_exact_variants()
        self.phonetic_patterns = self._build_phonetic_patterns()

    def _build_exact_variants(self) -> Set[str]:
        return {
            "mickey", "miki", "nikki", "mcgee", "vicky", "ricky", "matisse", "micky", "miggy", "micke", "michi",
            "meekie", "mickie", "micki", "mikki", "miky", "mikey", "mikie", "mikee", "mecky", "meckie", "meki",
            "mekki", "mikcy", "mickee", "mikcey", "mickkey", "micckey", "mickky", "miicky", "mackay", "mackey",
            "muckey",
        }

    def _build_phonetic_patterns(self) -> List[str]:
        return [r'\bm[ie]{1,2}(c|ck|ch)?k?[iey]{1,2}\b']

    def soundex(self, word: str) -> str:
        if not word:
            return "0000"
        word = word.upper()
        soundex_code = word[0]
        mapping = {
            'B': '1', 'F': '1', 'P': '1', 'V': '1',
            'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
            'D': '3', 'T': '3', 'L': '4', 'M': '5', 'N': '5', 'R': '6'
        }
        for char in word[1:]:
            if char in mapping:
                digit = mapping[char]
                if digit != soundex_code[-1]:
                    soundex_code += digit
        return soundex_code.ljust(4, '0')[:4]

    def extract_candidates(self, text: str) -> List[str]:
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        return [w for w in words if self.min_length <= len(w) <= self.max_length]

    def is_exact_variant(self, word: str) -> bool:
        return word.lower() in self.exact_variants

    def is_phonetic_match(self, word: str) -> Tuple[bool, str]:
        word_lower = word.lower()
        if word_lower == "mike":
            return False, ""
        if self.soundex(word) == self.soundex("miki") and JaroWinkler.similarity(word_lower, "miki") >= self.lexical_threshold:
            return True, f"soundex: {self.soundex(word)}"
        for pattern in self.phonetic_patterns:
            if re.match(pattern, word_lower):
                return True, f"regex_pattern: {pattern}"
        return False, ""

    def contains_miki_variant(self, text: str) -> Tuple[bool, List[Dict]]:
        matches = []
        for word in self.extract_candidates(text):
            match_info = {"word": word, "methods": [], "confidence": 0.0, "details": []}
            if self.is_exact_variant(word):
                match_info["methods"].append("exact")
                match_info["confidence"] = 1.0
                match_info["details"].append("exact_variant")
            is_phonetic, phonetic_detail = self.is_phonetic_match(word)
            if is_phonetic:
                match_info["methods"].append("phonetic")
                match_info["confidence"] = max(match_info["confidence"], self.phonetic_threshold)
                match_info["details"].append(phonetic_detail)
            if match_info["methods"]:
                matches.append(match_info)
        return len(matches) > 0, matches


_detector = MikiVariantDetector(phonetic_threshold=0.8, lexical_threshold=0.8)


def clean_miki_punctuation(text: str) -> str:
    """'miki,' -> 'miki' so the sentence splitter and the detector see the bare wake word."""
    cleaned_words = []
    for word in re.findall(r'\b\w+[^\s]*', text):
        word_base = word.strip(string.punctuation)
        is_variant, _ = _detector.contains_miki_variant(word_base)
        if is_variant:
            cleaned_words.append(re.sub(rf'({re.escape(word_base)})[{re.escape(string.punctuation)}]+$', r'\1', word))
        else:
            cleaned_words.append(word)
    return ' '.join(cleaned_words)


def hey_miki_closure(sentence):
    return fuzz.partial_ratio("hey miki", sentence.lower()) / 100


# ========================================================== token processor ===
class TokenStreamProcessor:
    """Enhanced token stream processor with Miki detection for real-time text analysis."""

    def __init__(self, miki_cls_bert=None, miki_cls_bert_tokenizer=None, miki_cls_fasttext=None, context_sentences: int = 2):
        if miki_cls_bert is None or miki_cls_bert_tokenizer is None or miki_cls_fasttext is None:
            raise ValueError("TokenStreamProcessor needs miki_cls_bert, its tokenizer and miki_cls_fasttext")
        self.full_transcript = ""
        self.miki_cls_bert = miki_cls_bert
        self.miki_cls_bert_tokenizer = miki_cls_bert_tokenizer
        self.miki_cls_fasttext = miki_cls_fasttext

        self.client_buffers: Dict[str, str] = {}
        self.client_sentence_history: Dict[str, deque] = {}
        self.context_sentences = context_sentences
        self.sentence_terminators = r'[.!?]'
        self.detector = _detector
        self.client_miki_flags: Dict[str, dict] = {}

    def contains_miki_simple(self, sentence: str):
        return self.detector.contains_miki_variant(sentence)

    def extract_sentences(self, client_id: str) -> List[str]:
        buffer = self.client_buffers[client_id]
        sentences = []
        matches = list(re.finditer(self.sentence_terminators, buffer))
        if matches:
            last_end = 0
            for match in matches:
                sentence = buffer[last_end:match.end()].strip()
                if sentence:
                    sentences.append(sentence)
                last_end = match.end()
            self.client_buffers[client_id] = buffer[last_end:].strip()
        return sentences

    def normalize_variants(self, text: str) -> Tuple[bool, str]:
        """Replace detected Miki variants with 'miki'. Returns (found_flag, modified_text)."""
        found, matches = self.contains_miki_simple(text)
        if not found:
            return False, text
        new_text = text
        for match in matches:
            new_text = re.sub(r'\b' + re.escape(match["word"]) + r'\b', "miki", new_text, flags=re.IGNORECASE)
        return True, new_text

    def process_token(self, client_id: str, token: str, speaker: str, process_text: ProcessText, onnx_classification=None) -> List[Dict]:
        if client_id not in self.client_buffers:
            self.client_buffers[client_id] = ""
            self.client_sentence_history[client_id] = deque(maxlen=self.context_sentences + 10)
            self.client_miki_flags[client_id] = {"positive": False, "negative": False}

        self.client_buffers[client_id] += token
        results = []
        for sentence in self.extract_sentences(client_id):
            self.client_sentence_history[client_id].append(sentence.strip())
            self.full_transcript += " " + sentence

            contains_miki, sentence = self.normalize_variants(process_text(sentence))
            miki_answerable = None

            if contains_miki:
                logger.info(f"Miki detected in sentence: {sentence.strip()}", client_id=client_id)
                # Hybrid-Ensemble: OR of RoBERTa and fastText (recall-biased: a missed question is worse)
                n_query = normalize_greeting(sentence.lower().strip().rstrip(string.punctuation))
                miki_bert_cls = predict_with_mikibert(self.miki_cls_bert, self.miki_cls_bert_tokenizer, n_query)
                miki_fasttext_cls = predict_with_fasttext(miki_cls_fasttext=self.miki_cls_fasttext, text=n_query)
                miki_answerable = miki_bert_cls | miki_fasttext_cls

                self.client_miki_flags[client_id]["positive"] = bool(miki_answerable)
                self.client_miki_flags[client_id]["negative"] = not bool(miki_answerable)

            results.append({"sentence": sentence.strip(), "contains_miki": contains_miki,
                            "miki_answerable": miki_answerable, "speaker": speaker})
        return results

    def cleanup_client(self, client_id: str):
        self.client_buffers.pop(client_id, None)
        self.client_sentence_history.pop(client_id, None)


# =============================================================== commands ===
def detect_signal(sentence: str, threshold: int = 85) -> Optional[Dict]:
    """
    'Miki, pause' / 'Miki, you can drop off' -> {"type": "pause"|"drop", "data": ...}.
    Same patterns as production, plus one guard: questions and long sentences are never commands
    (production's substring match turned "miki when did we close the deal" into a pause via "close").
    """
    signal_patterns = {
        "pause": {
            "regex": [r"\bstop\b", r"\bpause\b", r"\bhold on\b", r"\bwait\b", r"\bhalt\b", r"\bcancel\b",
                      r"\bterminate\b", r"\bshutdown\b", r"\bquit\b", r"\bhold\b", r"\bfreeze\b"],
            "semantic": ["stop", "pause", "hold on", "wait", "halt", "cancel", "terminate", "shutdown", "abort",
                         "hold", "freeze", "discontinue", "interrupt"],
            "phonetic": ["stp", "stawp", "stoap", "stahp", "pauz", "paus", "waitt", "wate", "holt", "kansil", "kwit"],
            "response": {"type": "pause", "data": "miki pause triggered."},
        },
        "drop": {
            "regex": [r"\bdrop\s*(off|now)?\b", r"\bleave\b", r"\bexit\b"],
            "semantic": ["drop", "drop off", "drop now", "leave", "leave now", "leave the meeting", "dismiss", "depart"],
            "phrases": ["you can drop off", "please leave the meeting", "you can leave now", "thanks you can leave",
                        "dismiss yourself", "drop now", "drop off"],
            "phonetic": ["drop", "drap", "leev", "leve"],
            "response": {"type": "drop", "data": "miki termination triggered."},
        },
    }
    sentence_lower = sentence.lower()
    words = sentence_lower.split()
    if re.search(r"\b(what|who|when|why|how|which|where)\b", sentence_lower) or len(words) > 8:
        return None

    def check_signal_type(patterns: dict) -> bool:
        if any(re.search(p, sentence_lower) for p in patterns.get("regex", [])):
            return True
        if any(p in sentence_lower for p in patterns.get("phrases", [])):
            return True
        if any(re.search(rf"\b{re.escape(w)}\b", sentence_lower) for w in patterns.get("semantic", [])):
            return True
        return any(fuzz.ratio(w, t) >= threshold
                   for w in words for t in patterns.get("phonetic", []) + patterns.get("semantic", []))

    for signal_type in ["drop", "pause"]:          # drop first: more specific
        if check_signal_type(signal_patterns[signal_type]):
            return dict(signal_patterns[signal_type]["response"])
    return None


# ======================================================== request handling ===
@timed("process_request_payload")
async def process_request_payload(request: dict, ws: WebSocket, tenant_name: str, meeting_id: str, tenant_mapping: dict):
    """
    Returns (is_interrupted, tokens, tenant_name, meeting_id, tenant_key, meeting_agent, cluster_name, speaker).
    """
    is_interrupted_raw = request.get("is_interrupted")
    is_interrupted = not (is_interrupted_raw == "False" or is_interrupted_raw is False or is_interrupted_raw is None)

    tokens = request.get("tokens", [])
    speaker = request.get("speaker", "")

    if not tokens:
        return (None, [], None, None, None, None, None, speaker)

    tenant_name = request.get("tenant_name", tenant_name)
    meeting_id = request.get("meeting_id", meeting_id)

    tenant_key = "tenant_" + tenant_name.replace(".", "_").replace("-", "_")
    meeting_agent = f"rs:_{meeting_id}_{tenant_key}"

    if tenant_key not in tenant_mapping:
        await safe_send(ws, {"type": "error", "data": "Invalid tenant"})
        await ws.close()
        return (None, [], None, None, None, None, None, "")

    cluster_name = tenant_mapping[tenant_key]
    return (is_interrupted, tokens, tenant_name, meeting_id, tenant_key, meeting_agent, cluster_name, speaker)


@timed("process_tokens_and_summarize")
async def process_tokens_and_summarize(ws, session, tenant_key, meeting_id, tokens, transcripts, transcript_cache, is_interrupted, tenant_name, miki_processor, process_text, astradb_cluster_connection, speaker, ENV="LOCAL"):
    """
    Handles the token-level processing, including Miki interaction and transcript building.
    Returns: A list of new sentences generated in this batch.   (unchanged control flow)
    """
    meeting_agent = f"rs:_{meeting_id}_{tenant_name}"
    if not hasattr(process_tokens_and_summarize, "last_speaker"):
        process_tokens_and_summarize.last_speaker = {}

    new_sentences = []
    for token in tokens:
        # BARGE-IN: a human talks while Miki is speaking -> STOP (the answer graph checks it before every sentence)
        if meeting_id in enter_streaming and is_interrupted:
            await safe_send(ws, {"type": "interrupted", "data": f"Request was interrupted at: `{token}`."})
            enter_streaming.pop(meeting_id, None)
            await redis_client.set(meeting_agent, "STOP", ex=2)
            logger.info(f"Meeting Agent STOP signal set for: {meeting_agent}")
            return new_sentences

        cleaned_token = clean_miki_punctuation(token)
        results = miki_processor.process_token(meeting_id, cleaned_token + " ", speaker, process_text, onnx_classification=None)
        if len(results) == 0:
            continue

        result = results[-1]
        await safe_send(ws, {"type": "miki_result", "data": result})

        # --- Store full transcript sentence-wise ---
        sentence = result.get("sentence", "")
        speaker = result.get("speaker", "").strip()

        if sentence:
            if meeting_id not in process_tokens_and_summarize.last_speaker or \
               process_tokens_and_summarize.last_speaker[meeting_id] != speaker:
                if speaker:
                    sentence = f"{speaker}: {sentence}"
                    process_tokens_and_summarize.last_speaker[meeting_id] = speaker

            transcripts[meeting_id] = " ".join(transcript_cache[meeting_id])
            transcript_cache[meeting_id].append(sentence)
            new_sentences.append(sentence)

        if result.get("contains_miki"):
            status = "answerable" if result.get("miki_answerable") == 1 else "not answerable"
            logger.info(f"[Miki]: {result['sentence']} → {status}", client_id=meeting_id)

            ans = result.get("miki_answerable")

            interrupt_json = detect_signal(result["sentence"])
            if ans == 1 and interrupt_json and interrupt_json["type"] in ["drop", "pause"]:
                interrupt_json["data"] = interrupt_json["data"].replace(".", " ") + f"at `{result['sentence']}`."
                await safe_send(ws, interrupt_json)

                if interrupt_json["type"] == "pause":
                    logger.log_pause_singnal(meeting_id=meeting_id)
                else:
                    logger.log_stop_singnal(meeting_id=meeting_id)

                await redis_client.set(meeting_agent, "STOP", ex=2)
                return new_sentences

            if ans == 1:
                query = result["sentence"]
                miki_final = hey_miki_closure(sentence) > .40
                if not miki_final:
                    break  # simply return the sentence -> new_sentences

                # ---------------- the only hand-off into LangGraph on the hot path ----------------
                asyncio.create_task(handle_new_request(ws, query, transcripts[meeting_id], meeting_id, tenant_name, is_interrupted, ENV))

    return new_sentences


@timed("handle_new_request")
async def handle_new_request(
    ws: WebSocket,
    query: str,
    transcription: str,
    meeting_id: str,
    tenant_name: str,
    is_interrupted: bool = False,
    ENV="LOCAL"
):
    """
    Phase II entry point. Runs the answer graph and relays its custom stream to the client:
        {"type": "sentence"}      -> {"type": "active", "data": ..., "language": ...}
        {"type": "interrupted"}   -> {"type": "interrupted", ...}           (then return)
        {"type": "agent_trace"}   -> {"type": "agent_trace", "data": ...}   (optional, MIKI_EMIT_AGENT_TRACE)
    and finally {"type": "idle"} - the same protocol the meeting bot already speaks.
    """
    from src.agents.answer_graph import answer_graph, contains_spanish

    meeting_agent = f"rs:_{meeting_id}_{tenant_name}"
    lng_type = "es" if contains_spanish(query) else "en"
    try:
        # Set interruption signal if flagged, else mark as running
        await redis_client.set(meeting_agent, "STOP" if is_interrupted else "RUN", ex=2 if is_interrupted else 5)

        intents = meeting_intents[meeting_id]                 # read by the Context Verification Agent
        intents["previous"], intents["current"] = intents["current"], query
        enter_streaming[meeting_id] = True

        initial_state = {
            "query": query,
            "transcription": transcription,
            "transcript_sentences": list(transcript_cache.get(meeting_id, [])),
            "meeting_id": meeting_id,
            "tenant_name": tenant_name,
            "meeting_agent": meeting_agent,
            "ENV": ENV,
        }
        async for event in answer_graph.astream(initial_state, stream_mode="custom"):
            if event["type"] == "sentence":
                await safe_send(ws, {"type": "active", "data": event["data"], "language": lng_type})
            elif event["type"] == "interrupted":
                await safe_send(ws, {"type": "interrupted", "data": "Request was interrupted by a new query",
                                     "language": lng_type})
                return
            elif event["type"] == "agent_trace" and confy.EMIT_AGENT_TRACE:
                await safe_send(ws, {"type": "agent_trace",
                                     "data": {"query": query, **{k: v for k, v in event.items() if k != "type"}}})

        await safe_send(ws, {"type": "idle", "data": ""})

    except WebSocketDisconnect:
        logger.info(f"Client disconnected from meeting: {meeting_id}")
    except Exception as e:
        logger.error(f"[handle_new_request] {e}", client_id=meeting_id)
        await safe_send(ws, {"type": "error", "data": str(e)})
    finally:
        enter_streaming.pop(meeting_id, None)


# ============================================================ persistence ===
async def insert_transcript_mongo(mongo_db, tenant_name: str, meeting_id: str, text: str, word_limit: int = 5000):
    if text.strip():
        mongo_db.transcripts[tenant_name][meeting_id].append(text.strip())


async def recover_transcript_mongo(mongo_db, tenant_name: str, meeting_id: str) -> Dict[str, Any]:
    chunks = mongo_db.transcripts[tenant_name].get(meeting_id, [])
    if not chunks:
        return {"status": True, "recovered_chunks": 0, "transcript_data": [""]}
    return {"status": True, "recovered_chunks": len(chunks), "transcript_data": [" ".join(chunks)]}


@timed("initiate_recovery_flag")
async def initiate_recovery_flag(meeting_id, tenant_key):
    from src.core.database import mongo_db
    recovery_result = await recover_transcript_mongo(mongo_db=mongo_db, tenant_name=tenant_key, meeting_id=meeting_id)

    if recovery_result["status"] and recovery_result["recovered_chunks"] > 0:
        transcript_cache[meeting_id] = recovery_result["transcript_data"]
        logger.info(f"[Recovery API] Recovered {recovery_result['recovered_chunks']} chunks for meeting {meeting_id}", client_id=meeting_id)
    else:
        transcript_cache[meeting_id] = [""]
    return False


async def safe_send(ws, data):
    try:
        await ws.send_json(data)
    except (RuntimeError, WebSocketDisconnect):
        pass  # WebSocket closed, ignore


def remove_meeting_ids(base_path: str = "meeting_ids"):
    """Remove meeting files older than half a day (43200 s)."""
    cutoff = int(time.time()) - 43200
    base_dir = Path(base_path)
    if not base_dir.exists():
        return
    for file_path in base_dir.glob("*_*.txt"):
        try:
            ts_str = file_path.name.split("_", 1)[0]
            if ts_str.isdigit() and int(ts_str) < cutoff:
                os.remove(file_path)
                logger.info(f"[REMOVED] {file_path}")
        except Exception as e:
            logger.error(f"[ERROR] Could not remove {file_path}: {e}")
