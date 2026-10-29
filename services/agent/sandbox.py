"""run_python's sandbox: one throwaway Docker container per run (playbook: "Docker sandbox only; no host mounts").

Hardening follows hermes-agent's Docker backend (tools/environments/docker.py): all capabilities dropped,
no-new-privileges, a PID limit, cgroup memory/CPU limits and a size-limited tmpfs. It goes further, since a run
needs nothing else: no network, a read-only root filesystem, an unprivileged user, and no mounts at all. The code
arrives on stdin, so no host file is shared.
"""
import asyncio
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
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", str(cfg["pids_limit"]), "--memory", cfg["memory"], "--memory-swap", cfg["memory"],
        "--cpus", str(cfg["cpus"]), "--user", "65534:65534", "--env", "HOME=/tmp",
        cfg["image"], "python", "-I", "-",  # -I: no user site, no env vars, no cwd on sys.path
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


class DockerSandbox:
    def __init__(self, cfg: dict[str, Any]):
        self._cfg = cfg

    async def run(self, code: str) -> RunResult:
        name = f"va-sandbox-{uuid.uuid4().hex[:12]}"
        limit = self._cfg["output_max_bytes"]
        proc = await asyncio.create_subprocess_exec(
            *docker_args(self._cfg, name), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        assert proc.stdin is not None
        proc.stdin.write(code.encode())
        await proc.stdin.drain()
        proc.stdin.close()
        out = asyncio.ensure_future(_read(proc.stdout, limit))
        err = asyncio.ensure_future(_read(proc.stderr, limit))
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), self._cfg["timeout_secs"])
        except TimeoutError:
            timed_out = True
            # Killing the CLI would leave the container running: kill the container by name.
            killer = await asyncio.create_subprocess_exec("docker", "kill", name, stdout=asyncio.subprocess.DEVNULL,
                                                          stderr=asyncio.subprocess.DEVNULL)
            await killer.wait()
            await proc.wait()
        stdout, stderr = await out, await err
        return RunResult(None if timed_out else proc.returncode, stdout.decode(errors="replace"),
                         stderr.decode(errors="replace"), timed_out)
