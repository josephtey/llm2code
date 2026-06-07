"""
Oracle abstraction: GroundTruthOracle (Python subprocess) + LLMOracle (OpenAI API).
"""

import os
import asyncio
import multiprocessing
from dataclasses import dataclass, field
from typing import Any, Callable

from cache import OracleCache

_DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------------------
# Subprocess helpers for GroundTruthOracle
# ---------------------------------------------------------------------------

def _gt_execute(source_code: str, inputs: list, result_queue):
    """Worker: exec source_code, call solution(*inputs), put result."""
    try:
        namespace = {}
        exec(source_code, namespace)  # nosec — controlled execution
        result = namespace["solution"](*inputs)
        result_queue.put(result)
    except Exception as e:
        result_queue.put(RuntimeError(str(e)))


# ---------------------------------------------------------------------------
# Base Oracle
# ---------------------------------------------------------------------------

@dataclass
class Oracle:
    id: str
    cache: OracleCache = field(default=None)

    def __post_init__(self):
        if self.cache is None:
            cache_path = os.path.join(_DEFAULT_RESULTS_DIR, "cache", f"{self.id}.json")
            self.cache = OracleCache(cache_path)

    async def query(self, inputs: list) -> Any:
        """Query oracle for given inputs, using cache."""
        cached = self.cache.get(inputs)
        if cached is not None:
            return cached
        result = await self._query_uncached(inputs)
        if result is not None:
            await self.cache.set(inputs, result)
        return result

    async def _query_uncached(self, inputs: list) -> Any:
        raise NotImplementedError

    async def query_batch(self, inputs_list: list, sem: asyncio.Semaphore) -> list[dict]:
        """Query oracle for a batch of inputs. Checks cache before acquiring semaphore."""
        async def _query_one(inputs):
            cached = self.cache.get(inputs)
            if cached is not None:
                return {"inputs": inputs, "expected_output": cached, "error": None}
            async with sem:
                result = await self._query_uncached(inputs)
            if result is not None:
                await self.cache.set(inputs, result)
            error = None if result is not None else "query error"
            return {"inputs": inputs, "expected_output": result, "error": error}

        return await asyncio.gather(*[_query_one(inp) for inp in inputs_list])


# ---------------------------------------------------------------------------
# GroundTruthOracle
# ---------------------------------------------------------------------------

@dataclass
class GroundTruthOracle(Oracle):
    source_code: str = ""
    timeout_seconds: int = 2

    async def _query_uncached(self, inputs: list) -> Any:
        return await asyncio.to_thread(self._run_subprocess, inputs)

    def _run_subprocess(self, inputs: list) -> Any:
        q = multiprocessing.Queue()
        p = multiprocessing.Process(target=_gt_execute, args=(self.source_code, inputs, q))
        p.start()
        p.join(timeout=self.timeout_seconds)
        if p.is_alive():
            p.terminate()
            p.join()
            return None
        if q.empty():
            return None
        result = q.get_nowait()
        if isinstance(result, RuntimeError):
            return None
        return result


# ---------------------------------------------------------------------------
# LLMOracle
# ---------------------------------------------------------------------------

@dataclass
class LLMOracle(Oracle):
    """Oracle backed by an LLM (default: GPT-5 via OpenAI)."""
    model: str = "gpt-5"
    prompt_template: str = ""
    response_parser: Callable = field(default=None)

    def __post_init__(self):
        super().__post_init__()
        if self.response_parser is None:
            self.response_parser = lambda r: int(r.strip())
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    async def _query_uncached(self, inputs: list) -> Any:
        prompt = self.prompt_template.format(inputs=inputs)
        try:
            client = self._get_client()
            kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            }
            # GPT-5 quirk: no temperature, no max_tokens params
            if "gpt-5" not in self.model:
                kwargs["temperature"] = 0.0
                kwargs["max_tokens"] = 200
            response = await client.chat.completions.create(**kwargs)
            raw = response.choices[0].message.content.strip()
            return self.response_parser(raw)
        except Exception as e:
            print(f"  [oracle error] inputs={inputs}: {e}")
            return None
