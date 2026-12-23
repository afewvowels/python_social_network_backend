"""Thin OpenAI-compatible client. Points at OpenRouter today, the home LiteLLM router later."""
import os
import time
from dataclasses import dataclass

from openai import OpenAI


@dataclass
class Reply:
    text: str
    model: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    cost: float


ALWAYS_THINKS: set[str] = set()
_held_until = 0.0
_held_model = None


def hold_llm(model: str, minutes: float = 15) -> None:
    """If SWITCHBOARD_URL is set (monolith runs one model or the image models at a time), ask it to
    have this model up and keep it for a while. Blocks while it swaps; re-asks every few minutes,
    or right away when the model changes."""
    global _held_until, _held_model
    url = os.environ.get("SWITCHBOARD_URL")
    if not url or (time.time() < _held_until and model == _held_model):
        return
    import urllib.parse
    import urllib.request
    q = urllib.parse.urlencode({"minutes": minutes, "model": model})
    req = urllib.request.Request(f"{url.rstrip('/')}/want/llm?{q}", data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            r.read()
        _held_until = time.time() + minutes * 60 / 2
        _held_model = model
    except Exception as e:
        print(f"  (switchboard: couldn't get the LLM: {e}; trying anyway)")
        _held_until = time.time() + 60


class LLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None):
        self.client = OpenAI(
            base_url=base_url or os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY"),
            timeout=180,      # a stuck request fails after 3 minutes instead of hanging the daily loop
        )

    def chat(self, model: str, system: str, user: str, temperature: float = 0.9,
             max_tokens: int = 400, reasoning: str = "none") -> Reply:
        # Some models always think and can't switch it off (gpt-oss, GPT-6.3); use their lowest setting.
        # Models that turn out to require it get remembered after the first refusal.
        hold_llm(model)
        always_thinks = "gpt-oss" in model or "gpt-6.3" in model or model in ALWAYS_THINKS
        if reasoning == "none" and always_thinks:
            reasoning = "low"
        try:
            return self._chat(model, system, user, temperature, max_tokens, reasoning)
        except Exception as e:
            if reasoning == "none" and "reason" in str(e).lower():
                ALWAYS_THINKS.add(model)
                print(f"  ({model} requires reasoning; using its lowest setting from now on)")
                return self._chat(model, system, user, temperature, max_tokens, "low")
            raise

    def _chat(self, model, system, user, temperature, max_tokens, reasoning) -> Reply:
        extra = {"usage": {"include": True}}
        if reasoning == "none":
            extra["reasoning"] = {"enabled": False}
        else:
            extra["reasoning"] = {"effort": reasoning, "exclude": True}
            # Thinking tokens count against max_tokens; leave room so the post itself isn't cut off.
            max_tokens += {"low": 1024, "medium": 3072, "high": 8192}.get(reasoning, 1024)
        t0 = time.time()
        r = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra,
        )
        dt = time.time() - t0
        u = r.usage
        cost = float(getattr(u, "cost", 0) or (u.model_extra or {}).get("cost", 0) or 0) if u else 0.0
        return Reply(
            text=(r.choices[0].message.content or "").strip(),
            model=model,
            seconds=dt,
            prompt_tokens=u.prompt_tokens if u else 0,
            completion_tokens=u.completion_tokens if u else 0,
            cost=cost,
        )
