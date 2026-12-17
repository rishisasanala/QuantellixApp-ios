from narration import active_agent

CANDIDATE_MODELS = ()

def get_gemini_api_key():
    return ""

def get_openai_api_key():
    return ""

def call_gemini_json(*args, **kwargs):
    agent = active_agent.get()
    return agent.complete(*args, **kwargs) if agent is not None else None

def call_gemini_chat(*args, **kwargs):
    return ""

def _safe_extract_text(response):
    return ""
