# fastapi imports
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

# pytho imports
from nltk.corpus import stopwords
from dotenv import load_dotenv
from typing import Dict
import warnings
import asyncio
import zipfile
import nltk
import json
import time
import os

# local imports
from src.core.utils import (
    process_tokens_and_summarize, 
    process_request_payload, 
    initiate_recovery_flag,
    TokenStreamProcessor, 
    RemovePunctuation, 
    ProcessText
)
from src.core.database import (
    process_sentence_to_kb_pipeline, 
    AstraDbClusterConnection, # astra
    build_the_mapping, 
    SessionManager
)
from src.core.models import load_fasttext_model,  load_model_from_hub
from src.core.logger import MikiSummarizerLogger
from src.core.globals import transcript_cache
from src.core.utils import remove_meeting_ids
from src.config import confy

# openai imports
from openai import OpenAI, AsyncOpenAI

openai_client = AsyncOpenAI()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# onnx imports
# from optimum.onnxruntime import ORTModelForSequenceClassification
# optimum-cli export onnx --model ddimri/miki_cls_v3-roberta cls_models/miki_cls_v3-roberta_onnx
task_type = "text-classification"
HEARTBEAT_INTERVAL = 5       # seconds between pings
HEARTBEAT_TIMEOUT = 30       # disconnect if no pong within 30s

warnings.filterwarnings("ignore")
try:
    stop_words = set(stopwords.words("english"))
except (LookupError, OSError, zipfile.BadZipFile):
    # Force re-download if missing or corrupted
    nltk.download("stopwords", force=True)
    stop_words = set(stopwords.words("english"))

logger = MikiSummarizerLogger(name=__name__, log_level=confy.log_level)

# Fast API initialization
ms_router = APIRouter()

remove_punctuation = RemovePunctuation()
miki_cls_bert, miki_cls_bert_tokenizer = load_model_from_hub(confy.MODEL_ID, hf_token=confy.HF_TOKEN, type="roberta")
miki_cls_fasttext = load_fasttext_model(str(confy.model_dir / 'miki_cls_v5.bin') )
# onnx_model = ORTModelForSequenceClassification.from_pretrained('cls_models/miki_cls_v3-roberta_onnx')
# onnx_classification = pipeline(
#     task_type,
#     model=onnx_model, 
#     tokenizer=miki_cls_bert_tokenizer,
#     device="cpu"
# )

process_text = ProcessText(remove_punctuation, stop_words=None)   

miki_processor = TokenStreamProcessor(
    miki_cls_bert=miki_cls_bert, 
    miki_cls_bert_tokenizer=miki_cls_bert_tokenizer,
    miki_cls_fasttext=miki_cls_fasttext,
    context_sentences=2
)

client = OpenAI()

tenant_mapping = build_the_mapping()
session_manager = SessionManager()
print(tenant_mapping)
astradb_cluster_connection = AstraDbClusterConnection()

load_dotenv()
ENV = confy.ENV

class MikiWebsocketManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, ws: WebSocket):
        await ws.accept()

        client_id = f"{ws.client.host}:{ws.client.port}"
        self.active_connections[client_id] = ws
        logger.info(f"[+] Connected: {client_id}", client_id=client_id)  
        return client_id
    
    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"[+] Disconnected: {client_id}")

websocket_manager = MikiWebsocketManager()


@ms_router.get("/")
async def read_root():
    return {"status": "Healthy"}

@ms_router.websocket("/api/miki/v2/ws/summarizer")
async def websocket_endpoint_v1(ws: WebSocket):
    # remove obselete meeting_ids (time interval: 12 hrs)
    remove_meeting_ids()

    client_id = await websocket_manager.connect(ws)
    logger.log_connection_start(client_id)

    transcript_recovery_flag = {}
    session = None
    tenant_name = ""
    meeting_id = ""

    transcripts = {}
    last_pong = time.time()

    async def send_heartbeat():
        """Send periodic ping and check for pong response"""
        nonlocal last_pong
        try:
            while True:
                await ws.send_json({"type": "ping", "timestamp": time.time()})
                logger.debug(f"Sent ping to client {client_id}")

                # Check pong timeout
                if time.time() - last_pong > HEARTBEAT_TIMEOUT:
                    logger.warning(f"Client {client_id} missed heartbeat → closing connection")
                    await ws.close()
                    break

                await asyncio.sleep(HEARTBEAT_INTERVAL)
        except Exception as e:
            logger.error(f"Heartbeat failed for client {client_id}: {str(e)}")

    try:
        logger.info(f"WebSocket connection established for client {client_id}")
        heartbeat_task = asyncio.create_task(send_heartbeat())

        while True:
            payload_str = await ws.receive_text()
            request = json.loads(payload_str)
            
            # --- Handle heartbeat messages ---
            if request.get("type") == "pong":
                last_pong = time.time()
                logger.debug(f"Received pong from client {client_id}")
                continue
            
            (
                is_interrupted, tokens, tenant_name, meeting_id, tenant_key, meeting_agent, cluster_name, speaker
            ) = await process_request_payload(request, ws, tenant_name, meeting_id, tenant_mapping)
            
            session = session or session_manager.get_session(cluster_name)

            # Log the request
            logger.log_request(client_id, meeting_id, bool(tokens), len(tokens) if tokens else 0)

            if not tokens:
                if not ws.client_state.CONNECTED:
                    break
                continue

            if meeting_id not in transcripts:
                transcripts[meeting_id] = ""
            
            start = time.time()
            # Step I: Initialize cached transcript for meeting: Recovery Mode: PODs Failure
            ## START
            if meeting_id not in transcript_recovery_flag:
                transcript_recovery_flag[meeting_id] = True

            if transcript_recovery_flag[meeting_id]:
                transcript_recovery_flag[meeting_id] = await initiate_recovery_flag(meeting_id, tenant_key) # initiate_recovery_flag(tenant_key, meeting_id, session)

                # Log recovery attempt
                logger.log_recovery(client_id, meeting_id, transcript_recovery_flag[meeting_id])
            ## END
            print(f"{time.time() - start:.2f}")
            
            # Step II: Process the tokens and build up the transcript
            new_sentences = await process_tokens_and_summarize(
                ws, session, tenant_key, meeting_id, tokens, transcripts, transcript_cache, is_interrupted, tenant_name, miki_processor,  process_text, astradb_cluster_connection, speaker, ENV
            )

            # Step III: If new sentences were added, asynchronously sync to the database
            if new_sentences:
                logger.log_transcript_update(client_id, meeting_id, len(new_sentences))
                logger.log_db_sync(client_id, meeting_id)
                asyncio.create_task(process_sentence_to_kb_pipeline(tenant_key, meeting_id, new_sentences, session, astradb_cluster_connection))
                
    except WebSocketDisconnect as err:
        logger.info(f"WebSocket disconnected for client {client_id}: {str(err)}")
        if 'heartbeat_task' in locals() and not heartbeat_task.cancelled():
            heartbeat_task.cancel()
        websocket_manager.disconnect(client_id)
    except Exception as err:
        logger.log_error(client_id, err, f"tenant={tenant_name}, meeting={meeting_id}")
        print(f"[!] Exception: {err}")

        # Cancel heartbeat immediately on error
        if 'heartbeat_task' in locals() and not heartbeat_task.cancelled():
            heartbeat_task.cancel()
        websocket_manager.disconnect(client_id)
    finally:
        if 'heartbeat_task' in locals() and not heartbeat_task.cancelled():
            heartbeat_task.cancel()

        logger.log_connection_end(client_id)
        websocket_manager.disconnect(client_id)
