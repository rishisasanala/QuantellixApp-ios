"""Run-scoped transport for the shell's hosted Agentic prompts."""
from contextvars import ContextVar
import json
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request
from verified_https import verified_opener

active_agent = ContextVar("active_agent", default=None)
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 128 * 1024


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HostedAgent:
    def __init__(self, origin: str, token: str):
        origin = origin.strip()
        url = urlsplit(origin)
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (
            url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None
            or url.path not in {"", "/"} or url.query or url.fragment
            or (url.scheme == "http" and not loopback)
        ):
            raise ValueError("Use an HTTPS server URL or an HTTP localhost URL.")
        token = token.strip()
        if len(token) < 24 or not token.isascii() or not token.isprintable():
            raise ValueError("Enter the narration server access token.")
        self.endpoint = f"{origin.rstrip('/')}/agentic"
        self.token = token
        self.opener = verified_opener(ProxyHandler({}), RejectRedirect()) if loopback else verified_opener(RejectRedirect())
        self.calls = 0
        self.unavailable = False

    def check_connection(self):
        request = Request(
            self.endpoint,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        try:
            with self.opener.open(request, timeout=8) as response:
                if json.loads(response.read(1024)) != {"connected": True}:
                    raise ValueError("This URL is not a SriyaAi agent server.")
        except HTTPError as error:
            if error.code == 401:
                raise ValueError("The agent server rejected the access token.") from error
            raise ValueError("The agent server did not accept the connection check.") from error
        except OSError as error:
            raise ValueError("Could not reach the agent server. Check the URL or the USB connection.") from error

    def complete(self, prompt, system_instruction="", *, response_schema=None,
                 allow_openai_fallback=True, **_):
        if self.unavailable or self.calls >= 4:
            return None
        data = json.dumps({
            "prompt": prompt,
            "system_instruction": system_instruction,
            "response_schema": response_schema,
            "allow_openai_fallback": allow_openai_fallback,
        }, allow_nan=False).encode()
        if len(data) > MAX_REQUEST_BYTES:
            return None
        request = Request(
            self.endpoint, data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        self.calls += 1
        try:
            with self.opener.open(request, timeout=30) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            if len(payload) > MAX_RESPONSE_BYTES:
                return None
            result = json.loads(payload)
        except (OSError, ValueError):
            self.unavailable = True
            return None
        return result if isinstance(result, dict) else None


class DirectGeminiAgent:
    """Call Gemini over HTTPS with a key entered by the device's owner."""

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )

    provider = "Google Gemini"

    def __init__(self, api_key):
        self.api_key = api_key.strip()
        if not self.api_key or not self.api_key.isascii() or not all(
            character.isalnum() or character in "-_" for character in self.api_key
        ):
            raise ValueError("Enter a valid Gemini or OpenAI API key.")
        self.opener = verified_opener(RejectRedirect())
        self.calls = 0

    def _generate(self, prompt, instruction, schema):
        config = {"responseMimeType": "application/json"}
        if schema is not None:
            config["responseJsonSchema"] = schema
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config}
        if instruction:
            body["systemInstruction"] = {"parts": [{"text": instruction}]}
        data = json.dumps(body, allow_nan=False).encode()
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError("The Gemini request is too large.")
        request = Request(
            self.endpoint, data=data,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        try:
            with self.opener.open(request, timeout=25) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            messages = {
                400: "Gemini rejected the API key or request.",
                401: "Gemini rejected the API key.",
                403: "This API key is not authorized to use Gemini.",
                429: "Gemini usage limit reached. Try again later.",
            }
            raise ValueError(messages.get(error.code, "Gemini is currently unavailable.")) from error
        except OSError as error:
            raise ValueError("Could not reach Gemini. Check the phone’s internet connection.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("The Gemini response is too large.")
        try:
            content = json.loads(raw)["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in content if not part.get("thought"))
            result = json.loads(text)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError("Gemini did not return a usable response.") from error
        if not isinstance(result, dict):
            raise ValueError("Gemini did not return a structured response.")
        return result

    def check_connection(self):
        self._generate('Return a JSON object with "connected" set to true.', "", {
            "type": "object", "properties": {"connected": {"type": "boolean"}},
            "required": ["connected"],
        })

    def complete(self, prompt, system_instruction="", *, response_schema=None, **_):
        if self.calls >= 4:
            return None
        self.calls += 1
        try:
            instruction = (
                "Write all human-facing analysis and recommendations in polished, professional English. "
                "Use precise business language and complete sentences. Keep identifiers and dataset labels verbatim."
            )
            result = self._generate(prompt, f"{instruction}\n{system_instruction}", response_schema)
        except ValueError:
            return None
        result["_llm_provider"] = self.provider
        return result

class DirectOpenAIAgent(DirectGeminiAgent):
    """Use the same structured chat model as the shell's OpenAI fallback."""

    endpoint = "https://api.openai.com/v1/chat/completions"
    provider = "OpenAI"

    def _generate(self, prompt, instruction, schema):
        body = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": instruction or "Respond with a JSON object."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if schema is not None:
            body["messages"][0]["content"] += "\nUse this JSON schema: " + json.dumps(schema)
        data = json.dumps(body, allow_nan=False).encode()
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError("The OpenAI request is too large.")
        request = Request(self.endpoint, data=data, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
        })
        try:
            with self.opener.open(request, timeout=25) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            if error.code in (401, 403):
                raise ValueError("OpenAI rejected the API key.") from error
            if error.code == 429:
                raise ValueError("OpenAI quota or rate limit reached.") from error
            raise ValueError("OpenAI did not accept the request.") from error
        except OSError as error:
            raise ValueError("Could not reach OpenAI. Check the phone’s internet connection.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("The OpenAI response is too large.")
        try:
            result = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError("OpenAI did not return a usable response.") from error
        if not isinstance(result, dict):
            raise ValueError("OpenAI did not return a structured response.")
        return result


def direct_agent(api_key):
    if api_key.strip().startswith("sk-"):
        return DirectOpenAIAgent(api_key)
    return DirectGeminiAgent(api_key)
