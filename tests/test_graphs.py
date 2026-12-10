"""Graph-level tests: each LangGraph decision, without the WebSocket."""
import asyncio

from src.agents.answer_graph import answer_graph
from src.agents.knowledge_graph import knowledge_graph
from src.core.database import astra_index

TRANSCRIPT = [
    "Raj: thanks for joining everyone",
    "Priya: our security team needs your soc 2 report before procurement can sign",
    "Raj: understood",
    "our nrr last year was 118 percent and the budget for the pilot is 50k",
]


def ask(query, sentences=TRANSCRIPT):
    return asyncio.run(answer_graph.ainvoke({
        "query": query, "transcription": " ".join(sentences), "transcript_sentences": sentences,
        "meeting_id": "m-graph", "tenant_name": "acme", "meeting_agent": "rs:_m-graph_acme", "ENV": "LOCAL"}))


def build_kb(sentences, meeting="m-kb"):
    return asyncio.run(knowledge_graph.ainvoke({
        "tenant_key": "tenant_acme", "meeting_id": meeting, "new_sentences": sentences,
        "meeting_summary": " ".join(TRANSCRIPT), "previous_intent": "", "current_intent": "", "round": 0}))


# ------------------------------------------------------------------ Phase II
def test_meeting_fact_is_answered_from_transcript_on_fast_path():
    out = ask("hey miki what is the budget for the pilot")
    assert out["route"] == "grounded"
    assert [a["source"] for a in out["attempts"]] == ["transcript"]
    assert out["attempts"][0]["mode"] == "fast-path"            # no LLM call needed
    assert "50k" in out["answer"] and out["answer"].startswith("Raj mentioned")


def test_definition_prefers_verified_knowledge_base():
    build_kb(["Raj: our nrr last year was 118 percent"])
    out = ask("hey miki what does nrr mean")
    assert out["attempts"][0]["source"] == "knowledge_base"
    assert out["grade"] >= 5
    assert "Net Revenue Retention" in out["answer"]


def test_fallback_chain_kb_then_transcript_then_web():
    out = ask("hey miki what is gdpr")
    assert [a["source"] for a in out["attempts"]] == ["knowledge_base", "transcript", "web"]
    assert [a["score"] for a in out["attempts"]][:2] == [0, 0]
    assert "GDPR" in out["answer"]


def test_nothing_found_is_honest():
    out = ask("hey miki what is the dress code for the offsite")
    assert out["grade"] < 5
    assert "couldn't find" in out["answer"]


def test_intro_route_skips_retrieval():
    out = ask("hey miki introduce yourself")
    assert out["route"] == "intro" and not out.get("attempts")
    assert "Miki" in out["answer"]


def test_recap_uses_transcript_only():
    out = ask("miki summarize the meeting so far")
    assert [a["source"] for a in out["attempts"]] == ["transcript"]
    assert out["answer"].startswith("Here's a quick recap")


# ------------------------------------------------------------------- Phase I
def test_cva_ingests_good_page_and_rejects_keyword_spam():
    out = build_kb(["Raj: our nrr last year was 118 percent"])
    by_url = {v["url"]: v["ingestion_decision"] for v in out["verdicts"]}
    assert by_url["https://example.org/metrics/net-revenue-retention"] == "ingest"
    assert by_url["https://seo.example.com/nrr-hacks"] == "skip"
    assert out["ingested"] >= 1
    assert all("nrr-hacks" not in d["url"] for d in astra_index.list())


def test_cva_rejects_generic_vendor_claim():
    out = build_kb(["Priya: our security team needs your soc 2 report before procurement can sign"])
    by_url = {v["url"]: v for v in out["verdicts"]}
    assert by_url["https://example.org/guides/what-is-soc-2"]["ingestion_decision"] == "ingest"
    assert by_url["https://example.net/blog/soc-2-adoption-among-saas-vendors"]["ingestion_decision"] == "skip"
    assert by_url["https://shop.example.com/soc-2-socks"]["ingestion_decision"] == "skip"


def test_all_rejected_triggers_one_query_rewrite_then_stops():
    out = build_kb(["Priya: we also need single sign on for all users"])
    rounds = sorted({v["round"] for v in out["verdicts"]})
    assert rounds == [1, 2]                                    # searched, rewrote once, searched again
    assert all(v["ingestion_decision"] == "skip" for v in out["verdicts"])
    assert not out.get("ingested")


def test_known_topic_is_not_searched_again():
    build_kb(["Raj: our nrr last year was 118 percent"])
    from src.agents import knowledge_graph as kg
    kg._recently_researched.clear()                            # bypass the cost guard; the KB check must still skip
    out = build_kb(["Raj: nrr is the metric the board cares about"], meeting="m-kb-2")
    assert out["queries"] == [] and not out.get("verdicts")


def test_questions_to_miki_are_not_researched_in_phase_one():
    out = build_kb(["Priya: hey miki what is gdpr"])
    assert out["keyphrases"] == []
