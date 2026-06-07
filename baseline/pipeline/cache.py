"""
Persistent oracle cache: maps serialized inputs -> output.
One cache file per oracle (keyed by oracle id).
"""

import os
import json
import asyncio


class OracleCache:
    """Persistent JSON cache mapping input list -> oracle output.

    Keys are JSON-serialized input lists for stable, order-independent hashing.
    Writes are async-safe via asyncio.Lock.
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = asyncio.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(path):
            with open(path) as f:
                self._cache: dict = json.load(f)
        else:
            self._cache = {}

    def _key(self, inputs: list) -> str:
        return json.dumps(inputs, sort_keys=True)

    def get(self, inputs: list):
        return self._cache.get(self._key(inputs))

    async def set(self, inputs: list, value) -> None:
        async with self._lock:
            self._cache[self._key(inputs)] = value
            with open(self.path, "w") as f:
                json.dump(self._cache, f)

    def __len__(self) -> int:
        return len(self._cache)
