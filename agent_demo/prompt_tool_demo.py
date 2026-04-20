"""Demo 2: prompt plus tool calling with OpenRouter.

Run:
    python agent_demo/prompt_tool_demo.py
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import APIStatusError, OpenAI, RateLimitError


MODEL = "qwen/qwen3-coder"
BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 45.0
MAX_TOKENS = 500


PROMPT = """
You are a weather-aware travel assistant.

Task:
Create a 2-day Pokhara trip from Kathmandu.

Rules:
- Use the weather tool before giving the answer
- Then adjust the itinerary based on the weather

Output:
- Weather summary
- Simple 2-day itinerary
""".strip()


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def get_weather(city: str) -> dict[str, Any]:
    weather = {
        "pokhara": {"condition": "light rain", "temperature_c": 21},
        "kathmandu": {"condition": "cloudy", "temperature_c": 24},
    }
    return weather.get(city.lower(), {"condition": "unknown", "temperature_c": "unknown"})


def read_api_key() -> str | None:
    for env_name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        env_value = os.getenv(env_name)
        if env_value:
            return env_value

    if not os.path.exists(".env"):
        return None

    with open(".env", "r", encoding="utf-8") as file:
        for line in file:
            for env_name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
                match = re.search(rf"{env_name}\s*=\s*(.+)", line.strip())
                if match:
                    return match.group(1).strip().strip("'\"")
    return None


def get_client() -> OpenAI:
    api_key = read_api_key()
    if not api_key:
        raise RuntimeError(
            "OpenRouter API key not found.\n"
            "Set OPENROUTER_API_KEY in your shell or .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        timeout=REQUEST_TIMEOUT,
        max_retries=1,
        default_headers={
            "HTTP-Referer": "https://localhost",
            "X-Title": "AI Agents Beginner Demo",
        },
    )


def create_completion(client: OpenAI, messages: list[dict[str, Any]]) -> Any:
    print("Sending request to OpenRouter...", flush=True)
    try:
        return client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=MAX_TOKENS,
        )
    except RateLimitError as error:
        raise RuntimeError(
            "OpenRouter rejected the request with a rate limit or quota error.\n"
            "Check your OpenRouter credits and key."
        ) from error
    except APIStatusError as error:
        raise RuntimeError(f"OpenRouter request failed: {error.status_code} {error.response.text}") from error
    except Exception as error:
        raise RuntimeError(
            "The request did not complete.\n"
            "This is usually a timeout, network issue, or model/provider issue on OpenRouter."
        ) from error


def print_title(title: str) -> None:
    print("\n" + "=" * 60, flush=True)
    print(title, flush=True)
    print("=" * 60, flush=True)


def main() -> None:
    client = get_client()

    print_title("PROMPT + TOOL CALLING")
    print(f"Model: {MODEL}", flush=True)
    print(f"Prompt:\n{PROMPT}\n", flush=True)

    messages: list[dict[str, Any]] = [{"role": "user", "content": PROMPT}]
    first_response = create_completion(client, messages)
    assistant_message = first_response.choices[0].message
    tool_calls = assistant_message.tool_calls or []

    if not tool_calls:
        print("Final answer:", flush=True)
        print(assistant_message.content or "")
        return

    messages.append(
        {
            "role": "assistant",
            "content": assistant_message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in tool_calls
            ],
        }
    )

    for call in tool_calls:
        arguments = json.loads(call.function.arguments)
        print(f"Tool call: {call.function.name}({call.function.arguments})", flush=True)
        result = get_weather(**arguments)
        print(f"Tool result: {json.dumps(result, indent=2)}\n", flush=True)

        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            }
        )

    final_response = create_completion(client, messages)
    print("Final answer:", flush=True)
    print(final_response.choices[0].message.content or "")


if __name__ == "__main__":
    main()
