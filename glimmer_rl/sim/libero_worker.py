"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Run the LIBERO embodiment in a subprocess
"""

# imports
from __future__ import annotations
import base64
import json
import selectors
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import TaskConfig
from ..reward import PhysicalState
from .libero_embodiment import LiberoEmbodiment


# ======================================================================
# wire format
# ======================================================================


def _encode_image(array: np.ndarray) -> dict:
    """Raw bytes, base64'd, with shape and dtype to rebuild.

    a 256x256x3 frame becomes ~1.5 MB of JSON text
    and several hundred milliseconds of parsing, per frame, per step.
    Base64 of the raw buffer is ~260 KB and effectively free.
    """

    contiguous = np.ascontiguousarray(array)
    return {
        "b64": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
    }


def _decode_image(payload: dict) -> np.ndarray:
    raw = base64.b64decode(payload["b64"])
    return np.frombuffer(raw, dtype=np.dtype(payload["dtype"])).reshape(
        payload["shape"]
    )


def _encode_start(start) -> dict | None:
    """Start -> JSON. The sim_state array travels as a plain list."""
    if start is None:
        return None
    return {
        "init_state": int(start.init_state),
        "settle_gripper": float(start.settle_gripper),
        "label": str(start.label),
        "sim_state": (
            None if start.sim_state is None
            else np.asarray(start.sim_state, dtype=float).tolist()
        ),
    }


def _decode_start(payload: dict | None):
    if payload is None:
        return None
    from ..starts import Start

    return Start(
        suite="",
        task_id=0,
        init_state=int(payload["init_state"]),
        sim_state=(
            None if payload.get("sim_state") is None
            else np.asarray(payload["sim_state"], dtype=float)
        ),
        settle_gripper=float(payload.get("settle_gripper", -1.0)),
        label=str(payload.get("label", "")),
    )


# ======================================================================
# child: serves one embodiment
# ======================================================================


def _serve() -> None:
    # stdout is the wire. robosuite, MuJoCo and LIBERO all print banners
    # and warnings to stdout, and a single stray line corrupts the
    # protocol -- so claim the real stdout for JSON and point everything
    # else at stderr, where it is still visible to a human.
    wire = sys.stdout
    sys.stdout = sys.stderr

    def reply(payload: dict) -> None:
        wire.write(json.dumps(payload) + "\n")
        wire.flush()

    embodiment: LiberoEmbodiment | None = None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            op = request["op"]

            if op == "open":
                if embodiment is not None:
                    embodiment.close()
                embodiment = LiberoEmbodiment(TaskConfig(**request["task"]))
                reply({"ok": True, "describe": embodiment.describe()})

            elif op == "reset":
                obs = embodiment.reset(_decode_start(request.get("start")))
                reply(
                    {
                        "ok": True,
                        "images": {
                            k: _encode_image(v)
                            for k, v in embodiment.images(obs).items()
                        },
                        "hand": embodiment.hand_position().tolist(),
                        "state": asdict(embodiment.read_state()),
                        "sim_steps": embodiment.sim_steps,
                    }
                )

            elif op == "move_to":
                obs, truncated = embodiment.move_to(
                    np.asarray(request["target"], dtype=float),
                    float(request["gripper"]),
                )
                reply(
                    {
                        "ok": True,
                        "truncated": bool(truncated),
                        "images": {
                            k: _encode_image(v)
                            for k, v in embodiment.images(obs).items()
                        },
                        "hand": embodiment.hand_position().tolist(),
                        "state": asdict(embodiment.read_state()),
                        "sim_steps": embodiment.sim_steps,
                    }
                )

            elif op == "idle":
                obs = embodiment.idle(request.get("steps"))
                reply(
                    {
                        "ok": True,
                        "truncated": False,
                        "images": {
                            k: _encode_image(v)
                            for k, v in embodiment.images(obs).items()
                        },
                        "hand": embodiment.hand_position().tolist(),
                        "state": asdict(embodiment.read_state()),
                        "sim_steps": embodiment.sim_steps,
                    }
                )

            elif op == "close":
                if embodiment is not None:
                    embodiment.close()
                reply({"ok": True})
                break

            else:
                reply({"ok": False, "error": f"unknown op: {op!r}"})

        except Exception as exc:
            # A Python-level error is reported and the worker stays up.
            # Only a segfault takes the process down, and the parent
            # handles that by noticing the pipe closed.
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


# ======================================================================
# parent: proxy with the embodiment's own method names
# ======================================================================

class WorkerError(RuntimeError):
    """The worker reported a Python-level failure but is still alive."""


class WorkerCrashed(WorkerError):
    """The worker process died or stopped responding. Episode is void."""


class EmbodimentWorker:
    """Parent-side handle. Mirrors LiberoEmbodiment's interface.

    Every method can raise WorkerCrashed. The trainer must treat that as
    an infrastructure failure and discard the episode -- never as a
    policy failure, which would teach the model that crashing is a
    cheap way to end a bad episode.
    """

    def __init__(self, cfg: TaskConfig, timeout_s: float = 300.0):
        self.cfg = cfg
        self.timeout_s = timeout_s
        self.process: subprocess.Popen | None = None
        self.describe: dict = {}
        self.restarts = 0
        self._start()

    # -- process lifecycle ---------------------------------------------

    def _start(self) -> None:
        env = dict(os.environ)
        env.setdefault("MUJOCO_GL", "egl")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,            # child's logs flow to our terminal
            text=True,
            bufsize=1,
            env=env,
        )
        self._selector = selectors.DefaultSelector()
        self._selector.register(self.process.stdout, selectors.EVENT_READ)
        self.describe = self._rpc({"op": "open", "task": asdict(self.cfg)})["describe"]

    def restart(self) -> None:
        """Rebuild the worker after a crash. Caller discards the episode."""
        self.kill()
        self.restarts += 1
        self._start()

    def kill(self) -> None:
        if self.process is None:
            return
        try:
            self._selector.close()
        except Exception:
            pass
        try:
            self.process.kill()
            self.process.wait(timeout=10)
        except Exception:
            pass
        self.process = None

    def close(self) -> None:
        try:
            if self.process is not None and self.process.poll() is None:
                self._rpc({"op": "close"})
        except Exception:
            pass
        self.kill()

    # -- rpc -------------------------------------------------------------

    def _rpc(self, request: dict) -> dict:
        if self.process is None or self.process.poll() is not None:
            raise WorkerCrashed("worker is not running")

        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, ValueError) as exc:
            raise WorkerCrashed(f"worker pipe closed on write: {exc}") from exc

        # A hung simulator must not hang training. Without this the
        # trainer blocks forever on readline and the run looks alive.
        if not self._selector.select(timeout=self.timeout_s):
            raise WorkerCrashed(f"worker silent for {self.timeout_s}s on {request['op']}")

        line = self.process.stdout.readline()
        if not line:
            code = self.process.poll()
            raise WorkerCrashed(f"worker exited (returncode={code})")

        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkerCrashed(f"unparseable reply: {line[:200]!r}") from exc

        if not response.get("ok"):
            raise WorkerError(response.get("error", "unknown worker error"))
        return response

    # -- the embodiment interface ---------------------------------------

    @staticmethod
    def _unpack(response: dict) -> dict:
        return {
            "images": {
                k: _decode_image(v) for k, v in response.get("images", {}).items()
            },
            "hand": np.asarray(response["hand"], dtype=float),
            "state": PhysicalState(**response["state"]),
            "sim_steps": int(response["sim_steps"]),
            "truncated": bool(response.get("truncated", False)),
        }

    def reset(self, start=None) -> dict:
        return self._unpack(
            self._rpc({"op": "reset", "start": _encode_start(start)})
        )

    def move_to(self, target, gripper: float) -> dict:
        return self._unpack(self._rpc({
            "op": "move_to",
            "target": np.asarray(target, dtype=float).tolist(),
            "gripper": float(gripper),
        }))

    def idle(self, steps: int | None = None) -> dict:
        return self._unpack(self._rpc({"op": "idle", "steps": steps}))

    @property
    def language(self) -> str:
        return self.describe.get("task", "")


if __name__ == "__main__":
    _serve()