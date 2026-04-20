"""Demo 1: bad prompt vs good prompt with OpenRouter.

Run:
    python agent_demo/prompt_demo.py
"""

from __future__ import annotations

import os
import re

from openai import APIStatusError, OpenAI, RateLimitError


MODEL = "qwen/qwen3-coder"
BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 45.0
MAX_TOKENS = 500


BAD_PROMPT = "Plan a 2-day trip to Pokhara."

GOOD_PROMPT = """
Role: You are a helpful travel planner.

Context: I am traveling from Kathmandu to Pokhara for 2 days.

Instruction: Create a practical trip plan.

Input:
- Budget: NPR 15,000
- Start city: Kathmandu
- Destination: Pokhara
- Duration: 2 days

Steps:
1. Suggest transport options
2. Estimate stay and food cost
3. Create a simple 2-day itinerary
4. Keep the total within budget

Tone: Clear and beginner-friendly

Output format:
- A short cost table
- A day-wise itinerary
- One final recommendation
""".strip()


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


def create_text_response(client: OpenAI, prompt: str) -> str:
    print("Sending request to OpenRouter...", flush=True)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content or ""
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

    print_title("1. BAD PROMPT")
    print(f"Model: {MODEL}", flush=True)
    print(f"Prompt:\n{BAD_PROMPT}\n", flush=True)
    print("Model output:", flush=True)
    print(create_text_response(client, BAD_PROMPT))

    print_title("2. GOOD PROMPT")
    print(f"Prompt:\n{GOOD_PROMPT}\n", flush=True)
    print("Model output:", flush=True)
    print(create_text_response(client, GOOD_PROMPT))


if __name__ == "__main__":
    main()
