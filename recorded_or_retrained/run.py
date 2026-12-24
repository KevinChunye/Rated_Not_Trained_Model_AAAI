"""Send one study's requests to one model and append the replies to runs/<study>/<model>.jsonl.

    python -m recorded_or_retrained.run main meta-llama/llama-4-scout             # show the plan, send nothing
    python -m recorded_or_retrained.run main meta-llama/llama-4-scout --execute   # send it (this costs money)

A rerun sends only the requests that have no reply yet. Keys are read from the environment variables in models.py.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .models import MODELS, PROVIDERS
from .studies import MODELS as STUDY_MODELS, plan

ATTEMPTS = 5


def path_for(study: str, model: str, root: Path = Path("runs")) -> Path:
    return root / study / f"{model.replace('/', '__')}.jsonl"


def load_replies(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["key"]: row["reply"] for row in map(json.loads, path.read_text().splitlines())}


def _sender(model: str):
    sdk, url, variable = PROVIDERS[MODELS[model].provider]
    key = os.getenv(variable) or ("none" if variable == "VLLM_API_KEY" else None)
    if not key:
        raise SystemExit(f"Set {variable} first.")
    if sdk == "anthropic":
        from anthropic import AsyncAnthropic
        client = AsyncAnthropic(api_key=key, base_url=url, max_retries=0, timeout=180)

        async def send(request):
            system, message = request["messages"]
            reply = await client.messages.create(model=request["model"], max_tokens=request["max_tokens"],
                                                 system=system["content"], messages=[message],
                                                 extra_body=request["extra_body"])
            stop = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}
            return {"content": "".join(b.text for b in reply.content if b.type == "text"),
                    "finish_reason": stop.get(reply.stop_reason, reply.stop_reason), "model": reply.model,
                    "usage": reply.usage.model_dump(mode="json")}
        return send
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=key, base_url=os.getenv("VLLM_BASE_URL", url) if variable == "VLLM_API_KEY" else url,
                         max_retries=0, timeout=180)

    async def send(request):
        reply = await client.chat.completions.create(**request)
        choice = reply.choices[0]
        return {"content": choice.message.content, "finish_reason": choice.finish_reason, "model": reply.model,
                "usage": reply.usage.model_dump(mode="json") if reply.usage else None}
    return send


async def collect(jobs: list[dict], path: Path, send, concurrency: int = 8, pause: float = 2.0) -> int:
    """Send the jobs that have no reply yet. Returns how many still have none."""
    done = load_replies(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gate, missing = asyncio.Semaphore(concurrency), 0
    with path.open("a") as out:
        async def one(job):
            nonlocal missing
            async with gate:
                for attempt in range(ATTEMPTS):
                    try:
                        reply = await send(job["request"])
                    except Exception as error:  # transport errors, rate limits and refused requests
                        if attempt == ATTEMPTS - 1:
                            missing += 1
                            print(f"no reply: {job['key']} ({type(error).__name__})")
                            return
                        await asyncio.sleep(pause * 2 ** attempt)
                    else:
                        out.write(json.dumps({"key": job["key"], "reply": reply}, ensure_ascii=False) + "\n")
                        out.flush()
                        return
        await asyncio.gather(*(one(job) for job in jobs if job["key"] not in done))
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=STUDY_MODELS)
    parser.add_argument("model")
    parser.add_argument("--execute", action="store_true", help="send the requests")
    parser.add_argument("--limit", type=int, help="only the first N requests of the plan")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    jobs, path = plan(args.study, args.model)[: args.limit], path_for(args.study, args.model)
    print(f"{args.study}, {args.model}: {len(jobs)} requests, {len(load_replies(path))} replies in {path}")
    if not args.execute:
        for message in jobs[0]["request"]["messages"]:
            print(f"\n--- {message['role']} ({jobs[0]['key']})\n{message['content']}")
        return
    missing = asyncio.run(collect(jobs, path, _sender(args.model), args.concurrency))
    print(f"{missing} requests have no reply; run the same command again to retry them." if missing else "Complete.")


if __name__ == "__main__":
    main()
