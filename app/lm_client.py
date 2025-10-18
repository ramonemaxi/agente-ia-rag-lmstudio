import os
from typing import List, Dict, Any, Optional

import httpx

LM_BASE_URL = os.environ.get("LM_BASE_URL", "http://192.168.2.84:5544/v1")
LM_MODEL = os.environ.get("LM_MODEL", "qwen3-4b-2507")
LM_API_KEY = os.environ.get("LM_API_KEY", "")  # LM Studio no lo requiere por defecto


async def chat_complete(messages: List[Dict[str, str]], model: Optional[str] = None, temperature: float = 0.2, max_tokens: int = 512) -> str:
    url = f"{LM_BASE_URL}/chat/completions"
    headers = {"Content-Type": "application/json"}
    # Permitir un apiKey opcional si se configura
    if LM_API_KEY:
        headers["Authorization"] = f"Bearer {LM_API_KEY}"
    payload: Dict[str, Any] = {
        "model": model or LM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # LM Studio acepta stream, pero mantendremos simple
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        # OpenAI-like response
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            # fallback a otras formas
            if isinstance(data, dict) and "choices" in data and data["choices"]:
                choice = data["choices"][0]
                if isinstance(choice, dict):
                    if "text" in choice:
                        return choice["text"]
            return str(data)
