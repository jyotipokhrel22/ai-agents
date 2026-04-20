# AI Agents Beginner Demo

This demo is split into three standalone files inside `agent_demo/`.

## Run each section

```bash
python agent_demo/prompt_demo.py
python agent_demo/prompt_tool_demo.py
python agent_demo/react_demo.py
```

By default, it runs against OpenRouter using Qwen models.

Set your OpenRouter API key first:

```bash
export OPENROUTER_API_KEY=your_key_here
python agent_demo/prompt_demo.py
python agent_demo/prompt_tool_demo.py
python agent_demo/react_demo.py
```

Current default model:

- All three demos use `qwen/qwen3-coder`

These scripts use the OpenAI Python SDK with OpenRouter's OpenAI-compatible base URL.
Each request also caps `max_tokens` at `500` to avoid burning through credits during the demo.

## Live flow

1. Open `agent_demo/prompt_demo.py`
2. Open `agent_demo/prompt_tool_demo.py`
3. Open `agent_demo/react_demo.py`

## Teaching line

- Bad prompt: vague request
- Good prompt: clear task and structure
- Prompt + tools: model can ask for outside capability
- ReAct agent: model can act, observe, and continue
