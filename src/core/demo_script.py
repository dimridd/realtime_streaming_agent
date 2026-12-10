"""
The scripted meeting used by tests, scripts/simulate_meeting.py and the /demo page.
Each line is (speaker, text). Payloads follow the production protocol:
    {"tokens": [...], "speaker": ..., "tenant_name": ..., "meeting_id": ..., "is_interrupted": "False"}
"""
DEMO_TENANT = "acme"
DEMO_MEETING = "demo-meeting-001"

DEMO_SCRIPT = [
    ("Raj", "Thanks for joining everyone."),
    ("Priya", "Our security team needs your SOC 2 report before procurement can sign."),
    ("Raj", "Understood. Our NRR last year was 118 percent and the budget for the pilot is 50k."),
    ("Priya", "We also need single sign on for all users."),
    ("Priya", "I told Mickey about the rollout yesterday."),                 # mentions Miki, not a request
    ("Priya", "Hey Miki, introduce yourself."),                              # intro route
    ("Priya", "Hey Miki, what is the budget for the pilot?"),                # transcript (fast path)
    ("Raj", "Hey Miki, what does NRR mean?"),                                # knowledge base (built by Phase I)
    ("Priya", "Hey Miki, what is GDPR?"),                                    # transcript -> KB -> web fallback
    ("Raj", "Miki, summarize the meeting so far."),                          # recap
]


def payload(speaker: str, text: str, interrupted: bool = False, meeting_id: str = DEMO_MEETING,
            tenant: str = DEMO_TENANT) -> dict:
    return {"tokens": text.split(" "), "speaker": speaker, "tenant_name": tenant, "meeting_id": meeting_id,
            "is_interrupted": "True" if interrupted else "False"}
