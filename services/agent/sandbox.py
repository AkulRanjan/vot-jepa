"""run_python's sandbox: one throwaway Docker container per run (playbook: "Docker sandbox only; no host mounts").

Hardening follows hermes-agent's Docker backend (tools/environments/docker.py): all capabilities dropped,
no-new-privileges, a PID limit, cgroup memory/CPU limits and a size-limited tmpfs. It goes further, since a run
needs nothing else: no network, a read-only root filesystem, an unprivileged user, and no mounts at all. The code
arrives on stdin, so no host file is shared.
"""
import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class RunResult:
    exit_code: int | None  # None: killed at the timeout
    stdout: str
    stderr: str
    timed_out: bool


class Sandbox(Protocol):
    async def run(self, code: str) -> RunResult: ...


def docker_args(cfg: dict[str, Any], name: str) -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name, "--pull", "never",  # pulled once (ensure_image)
        "--network", "none", "--read-only", "--tmpfs", f"/tmp:rw,nosuid,nodev,size={cfg['tmpfs_size']}",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", str(cfg["pids_limit"]), "--memory", cfg["memory"], "--memory-swap", cfg["memory"],
        "--cpus", str(cfg["cpus"]), "--user", "65534:65534", "--env", "HOME=/tmp", cfg["image"],
        # The limit holds inside the container even if this process dies; -I: no user site, env vars or cwd.
        "timeout", "-s", "KILL", str(cfg["timeout_secs"]), "python", "-I", "-",
    ]


async def _read(stream: asyncio.StreamReader | None, limit: int) -> bytes:
    """Up to `limit` bytes, then keeps draining so a chatty program cannot block on a full pipe."""
    if stream is None:
        return b""
    kept = bytearray()
    while chunk := await stream.read(65536):
        if len(kept) < limit:
            kept.extend(chunk[: limit - len(kept)])
    return bytes(kept)


async def _docker(*args: str, wait_secs: float | None = None) -> int:
    proc = await asyncio.create_subprocess_exec("docker", *args, stdout=asyncio.subprocess.DEVNULL,
                                                stderr=asyncio.subprocess.DEVNULL)
    try:
        return await asyncio.wait_for(proc.wait(), wait_secs)
    except TimeoutError:
        proc.kill()
        return -1
    except asyncio.CancelledError:  # a task deadline: never leave the docker CLI running behind it
        proc.kill()
        raise


class SandboxUnavailable(RuntimeError):
    pass


class DockerSandbox:
    def __init__(self, cfg: dict[str, Any]):
        self._cfg = cfg
        self._image_ready = False
        self._image_lock = asyncio.Lock()

    async def ensure_image(self) -> None:
        """Pulls the pinned image once, so no run waits on a download (runs use --pull never). Raises if it
        cannot be had: every run would fail anyway."""
        async with self._image_lock:
            if self._image_ready:
                return
            if await _docker("image", "inspect", self._cfg["image"], wait_secs=self._cfg["kill_wait_secs"]) != 0 \
                    and await _docker("pull", self._cfg["image"], wait_secs=self._cfg["pull_timeout_secs"]) != 0:
                raise SandboxUnavailable(f"cannot pull {self._cfg['image']}")
            self._image_ready = True

    async def run(self, code: str) -> RunResult:
        await self.ensure_image()  # a no-op after the first time (the eval and tests have no worker start-up)
        name = f"{self._cfg['name_prefix']}{uuid.uuid4().hex[:12]}"
        cfg, limit = self._cfg, self._cfg["output_max_bytes"]
        proc = await asyncio.create_subprocess_exec(
            *docker_args(cfg, name), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out = asyncio.ensure_future(_read(proc.stdout, limit))
        err = asyncio.ensure_future(_read(proc.stderr, limit))
        started = time.monotonic()
        try:
            assert proc.stdin is not None
            proc.stdin.write(code.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            await asyncio.wait_for(proc.wait(), cfg["timeout_secs"] + cfg["start_grace_secs"])
        except TimeoutError:
            pass
        finally:
            if proc.returncode is None:
                # Cancelled (task deadline, shutdown) or stuck: kill the container by name; killing the CLI alone
                # would leave it running. Shielded, so a cancellation cannot skip the cleanup.
                await asyncio.shield(self._kill(name, proc))
        stdout, stderr = await out, await err
        # timeout -s KILL exits 137 (128 + SIGKILL); a host-side kill leaves the run without a clean exit. The
        # elapsed time tells a timeout from an out-of-memory kill, which is also 137.
        timed_out = (proc.returncode == 137 or proc.returncode is None or proc.returncode < 0) and \
            time.monotonic() - started >= cfg["timeout_secs"]
        return RunResult(None if timed_out else proc.returncode, stdout.decode(errors="replace"),
                         stderr.decode(errors="replace"), timed_out)

    async def _kill(self, name: str, proc: asyncio.subprocess.Process) -> None:
        await _docker("kill", name, wait_secs=self._cfg["kill_wait_secs"])
        if proc.returncode is None:
            proc.kill()
        try:
            await asyncio.wait_for(proc.wait(), self._cfg["kill_wait_secs"])
        except TimeoutError:
            pass
