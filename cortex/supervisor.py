"""
Autonomous process supervisor and POSIX/Windows signal trap harness.
Orchestrates graceful component teardown, memory buffer flushing, and persistent state synchronization.
"""

import asyncio
import signal
from collections.abc import Callable
from typing import Any


class SystemSupervisor:
    def __init__(self):
        self._shutdown_hooks: list[Callable[[], Any]] = []
        self._is_shutting_down = False
        self._loop: asyncio.AbstractEventLoop | None = None

    def register_shutdown_hook(self, hook: Callable[[], Any]):
        self._shutdown_hooks.append(hook)

    def attach_signal_handlers(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        for sig in (signal.SIGINT, signal.SIGTERM):
            def _on_signal(s: signal.Signals = sig) -> None:
                asyncio.create_task(self.shutdown(s))

            try:
                loop.add_signal_handler(sig, _on_signal)
            except NotImplementedError:
                # Windows event loop fallback
                signal.signal(
                    sig,
                    lambda s, _f: asyncio.run_coroutine_threadsafe(self.shutdown(signal.Signals(s)), loop),
                )

    async def shutdown(self, sig: signal.Signals | None = None):
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        print(f"[Supervisor] Triggered graceful shutdown (signal: {sig}). Running {len(self._shutdown_hooks)} teardown hooks...")
        
        for hook in reversed(self._shutdown_hooks):
            try:
                if asyncio.iscoroutinefunction(hook):
                    await hook()
                else:
                    hook()
            except Exception as e:  # noqa: BLE001 — teardown hooks must not abort remaining cleanups
                print(f"[Supervisor] Error in teardown hook: {e}")

        print("[Supervisor] All subsystems cleanly halted.")
