"""Tinker capability checks and Inkling's official text rendering."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import logging
import os
from hashlib import sha256
from urllib.request import urlopen
import random
import re
import statistics
import time

import tinker
from tinker._client import AsyncTinker
from tinker.lib.retry_handler import RetryConfig

from .config import EFFORT, MAX_TOKENS, MODEL, RANK, RESULTS, SEED, lock_json, progress

def load_credentials():
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("Set TINKER_API_KEY in the environment")
    # The SDK can log HTTP error bodies at warning level.
    logging.getLogger("tinker").setLevel(logging.CRITICAL + 1)


async def available_model():
    load_credentials()
    async with AsyncTinker(max_retries=0, timeout=15) as client:
        supported = (await client.service.get_server_capabilities()).supported_models
    names = [m.get("model_name", "") if isinstance(m, dict) else m.model_name for m in supported]
    if MODEL in names:
        return MODEL
    alternatives = [n for n in names if "inkling-2-mini" in n.lower() and n.lower().endswith(":free")]
    if len(alternatives) == 1:
        return alternatives[0]
    raise RuntimeError("capabilities did not identify one free Inkling 2 Mini model")


# Text-only branch of the model publisher's pinned chat_template.jinja.
TOKENIZER_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


class InklingRenderer:
    roles = {"system": "system", "user": "user", "assistant": "model"}
    end = "<|end_message|>"
    stop_token = "<|content_model_end_sampling|>"

    def __init__(self, effort=EFFORT):
        self.effort = effort
        from tokenizers import Tokenizer
        from .config import ROOT

        loc = ROOT / ".cache" / f"inkling2-tokenizer-{TOKENIZER_REVISION}.json"
        if not loc.exists():
            url = (f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/"
                   f"{TOKENIZER_REVISION}/tokenizer.json")
            with urlopen(url, timeout=45) as response:
                raw = response.read(30 * 1024 * 1024)
            if sha256(raw).hexdigest() != TOKENIZER_SHA256:
                raise ValueError("Inkling tokenizer download hash mismatch")
            loc.parent.mkdir(exist_ok=True)
            loc.write_bytes(raw)
        if sha256(loc.read_bytes()).hexdigest() != TOKENIZER_SHA256:
            raise ValueError("cached Inkling tokenizer hash mismatch")
        self.tokenizer = Tokenizer.from_file(str(loc))
        self.stop = [self.tokenizer.token_to_id(self.stop_token)]
        if self.stop != [200006]:
            raise ValueError("Inkling tokenizer stop ID differs from generation config")

    def build(self, messages):
        frames = []
        effort_added = False
        for row in messages:
            role = row["role"]
            if role != "system" and not effort_added:
                frames.append(f"<|message_system|><|content_text|>Thinking effort level: {self.effort}{self.end}")
                effort_added = True
            name = self.roles[role]
            if role == "assistant" and row.get("reasoning_content"):
                frames.append(f"<|message_model|><|content_thinking|>{row['reasoning_content']}{self.end}")
            if row["content"] or not row.get("reasoning_content"):
                frames.append(f"<|message_{name}|><|content_text|>{row['content']}{self.end}")
            if role == "assistant":
                frames.append(self.stop_token)
        if not effort_added:
            frames.append(f"<|message_system|><|content_text|>Thinking effort level: {self.effort}{self.end}")
        return tinker.ModelInput.from_ints(self.tokenizer.encode("".join(frames), add_special_tokens=False).ids)

    def decode(self, tokens):
        decoded = self.tokenizer.decode(tokens, skip_special_tokens=False)
        text = re.findall(r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
                          decoded, re.S)
        reasoning = re.findall(r"<\|content_thinking\|>(.*?)(?=<\|end_message\|>|$)", decoded, re.S)
        if not text and "<|content_thinking|>" not in decoded:
            text = [self.tokenizer.decode(tokens, skip_special_tokens=True)]
        return "\n".join(text), "\n".join(reasoning)


@dataclass
class Sample:
    prompt: list[int]
    tokens: list[int]
    logprobs: list[float]
    text: str
    reasoning: str = ""
    stop_reason: str | None = None


def cispo_datum(sample, advantage, base_logprobs=None, beta=0.0):
    if len(sample.logprobs) != len(sample.tokens) or not sample.tokens or not sample.prompt:
        raise ValueError("Tinker response lacks aligned sampled log probabilities")
    prefix = len(sample.prompt) - 1
    tokens = sample.prompt + sample.tokens
    advantages = [advantage] * len(sample.tokens)
    if base_logprobs is not None:
        token_logprobs = base_logprobs[len(sample.prompt):]
        if len(token_logprobs) != len(sample.tokens) or any(lp is None for lp in token_logprobs):
            raise ValueError("Tinker base log probabilities are not aligned")
        advantages = [advantage - beta * (policy - base)
                      for policy, base in zip(sample.logprobs, token_logprobs, strict=True)]
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "logprobs": [0.0] * prefix + sample.logprobs,
                        "advantages": [0.0] * prefix + advantages},
    )


class TinkerPolicy:
    def __init__(self, client, renderer=None, concurrency=16):
        self.client = client
        self.renderer = renderer or InklingRenderer()
        self.semaphore = asyncio.Semaphore(concurrency)
        self.events = []
        self.rng = random.Random(SEED)

    async def sample(self, messages, count=1, temperature=0.0, max_tokens=MAX_TOKENS, seed=SEED):
        if count < 1:
            raise ValueError("sample count must be positive")
        if count > 1:
            # Tinker applies a single SamplingParams.seed to every sequence in a
            # multi-sample call, returning identical completions (THE-173). Fan
            # out distinct per-sample seeds through the shared concurrency limit.
            tasks = [
                asyncio.ensure_future(
                    self.sample(
                        messages, 1, temperature, max_tokens=max_tokens,
                        seed=None if seed is None else (seed + i) % (2**31 - 1),
                    )
                )
                for i in range(count)
            ]
            try:
                groups = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            return [sample for group in groups for sample in group]
        prompt = self.renderer.build(messages)
        params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature, top_p=.95 if temperature else 1.0,
            stop=self.renderer.stop, seed=seed,
        )
        start = time.monotonic()
        queue_wait = api_wall = 0.0
        for attempt in range(7):
            try:
                queued = time.monotonic()
                async with self.semaphore:
                    acquired = time.monotonic()
                    queue_wait += acquired - queued
                    try:
                        result = await self.client.sample(prompt, count, params)
                    finally:
                        api_wall += time.monotonic() - acquired
                break
            except tinker.APIStatusError as exc:
                if exc.status_code != 429:
                    raise
                if attempt == 6:
                    self.events.append({"status": 429, "wait_s": 0.0})
                    raise
                value = exc.response.headers.get("Retry-After", "")
                delay = min(60, max(1, float(value))) if re.fullmatch(r"\d+(?:\.\d+)?", value) else (
                    min(45, 2**attempt) + self.rng.random()
                )
                self.events.append({"status": 429, "wait_s": delay})
                await asyncio.sleep(delay)
        self.events.append({"status": 200, "wall_s": time.monotonic() - start,
                            "queue_wait_s": queue_wait, "api_wall_s": api_wall,
                            "prompt_tokens": prompt.length, "sample_tokens": sum(len(s.tokens) for s in result.sequences)})
        return [Sample(prompt.to_ints(), list(s.tokens), list(s.logprobs or []),
                       *self.renderer.decode(list(s.tokens)), stop_reason=s.stop_reason) for s in result.sequences]


async def sampling_client(service, model, model_path=None):
    return await service.create_sampling_client(
        base_model=None if model_path else model, model_path=model_path,
        retry_config=RetryConfig(enable_retry_logic=False, progress_timeout=180),
    )


async def probe():
    row = {"phase": "0a", "requested_model": MODEL, "modal_spend_usd": "0.000000",
           "model_id": None, "sample": "unverified", "cispo": "unverified"}
    try:
        model = await available_model()
        row["model_id"] = model
        renderer = InklingRenderer()
        row.update({"tokenizer": "H200k text tokenizer", "tokenizer_sha256": TOKENIZER_SHA256,
                    "chat_template": f"Inkling-2-Mini text template at {TOKENIZER_REVISION}",
                    "effort": EFFORT})
        service = tinker.ServiceClient()
        policy = TinkerPolicy(await sampling_client(service, model), renderer)
        messages = [{"role": "user", "content": "Reply with a small CUDA vector add kernel."}]
        sample = (await policy.sample(messages, max_tokens=128))[0]
        await asyncio.gather(*(policy.sample(messages, max_tokens=128, seed=SEED + i) for i in range(8)))
        timing = [e["wall_s"] for e in policy.events if e["status"] == 200]
        row.update({"sample": "verified", "sampling_requests": policy.events,
                    "sampling_median_s": statistics.median(timing),
                    "observed_429": sum(e["status"] == 429 for e in policy.events)})
        async with asyncio.timeout(240):
            training = await service.create_lora_training_client(base_model=model, rank=RANK, seed=SEED)
            response = await training.forward_backward([cispo_datum(sample, 1.0)], loss_fn="cispo")
        row["cispo"] = "verified" if response.loss_fn_outputs else "missing loss output"
        row["status"] = "ok" if row["cispo"] == "verified" else "failed"
    except Exception as exc:
        row.update({"status": "blocked", "error_type": type(exc).__name__,
                    "http_status": getattr(exc, "status_code", None)})
    lock_json(RESULTS / "phase0a_tinker_probe.json", row)
    progress(f"Tinker Phase 0a {row['status']} (CISPO {row['cispo']}).")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if asyncio.run(probe())["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
