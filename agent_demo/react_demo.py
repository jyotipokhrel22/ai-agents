"""Demo 3: simple ReAct agent with OpenRouter.

Run:
    python agent_demo/react_demo.py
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


AGENT_PROMPT = """
You are a cautious travel-planning agent.

Goal:
Create a 2-day Pokhara trip from Kathmandu under NPR 15,000.

Rules:
- You must call both available tools before giving the final answer
- First call get_weather for Pokhara
- Then call estimate_trip_cost with a practical transport option and nights=1
- You must use the exact values returned by the tools
- You must explain how the weather changes the itinerary
- If tool results are missing, do not give a final answer
- Do not book anything

Output:
- Section 1: Tool findings
- Section 2: Budget breakdown using exact tool values
- Section 3: Weather-adjusted 2-day itinerary
- Section 4: Final recommendation
- Section 5: Assumptions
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
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_trip_cost",
            "description": "Estimate trip cost.",
            "parameters": {
                "type": "object",
                "properties": {
                    "transport": {"type": "string"},
                    "nights": {"type": "integer"},
                },
                "required": ["transport", "nights"],
                "additionalProperties": False,
            },
        },
    },
]


def get_weather(city: str) -> dict[str, Any]:
    weather = {
        "pokhara": {"condition": "light rain", "temperature_c": 21},
        "kathmandu": {"condition": "cloudy", "temperature_c": 24},
    }
    return weather.get(city.lower(), {"condition": "unknown", "temperature_c": "unknown"})


def estimate_trip_cost(transport: str, nights: int) -> dict[str, Any]:
    transport_prices = {"bus": 1800, "tourist bus": 2500, "flight": 9000}
    transport_cost = transport_prices.get(transport.lower(), 2500)
    hotel_cost = 1800 * nights
    food_cost = 1200 * (nights + 1)
    return {
        "transport": transport,
        "transport_cost_npr": transport_cost,
        "hotel_cost_npr": hotel_cost,
        "food_cost_npr": food_cost,
        "total_cost_npr": transport_cost + hotel_cost + food_cost,
    }


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "get_weather":
        return get_weather(**arguments)
    if name == "estimate_trip_cost":
        return estimate_trip_cost(**arguments)
    raise ValueError(f"Unknown tool: {name}")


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

    print_title("REACT AGENT DEMO")
    print(f"Model: {MODEL}", flush=True)
    print(f"Agent prompt:\n{AGENT_PROMPT}\n", flush=True)

    messages: list[dict[str, Any]] = [{"role": "user", "content": AGENT_PROMPT}]

    while True:
        response = create_completion(client, messages)
        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []

        if not tool_calls:
            print("Final agent answer:", flush=True)
            print(assistant_message.content or "")
            break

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
            print(f"Action: {call.function.name}({call.function.arguments})", flush=True)
            result = run_tool(call.function.name, arguments)
            print(f"Observation: {json.dumps(result, indent=2)}\n", flush=True)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )


if __name__ == "__main__":
    main()
