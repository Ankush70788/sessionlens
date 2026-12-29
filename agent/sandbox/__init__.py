"""Where the agent's shell commands run.

An executor has one method, `exec(command, timeout) -> ExecResult`. The `run` tool does not care
which one it gets:

- HostExecutor runs on your own machine. Only for tests and trusted use.
- DockerSandbox runs inside a locked-down container. This is the real wall:

    --network none               no internet: nothing can be downloaded or sent out
    --read-only + tmpfs /tmp     the container's own system files cannot be changed
    -v workspace:/workspace      the only writable folder is the run's copy of the repo
    -v data:/workspace/data:ro   the data is mounted on top, read-only
    --memory / --cpus / --pids-limit   a runaway experiment or fork bomb hits a ceiling
    --cap-drop ALL, no-new-privileges  no root powers, even if something tries to gain them

Files that should be secret (test.tsv, dev half B) are not hidden by rules: they are simply never
copied into the workspace, so no command, however clever, can read them.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = "sessionlens-sandbox:1"
DOCKERFILE_DIR = Path(__file__).resolve().parent


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxError(RuntimeError):
    pass


class HostExecutor:
    """No isolation at all: the command runs on this machine, in the workspace folder."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def exec(self, command: str, timeout: int) -> ExecResult:
        try:
            r = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired as e:
            return ExecResult(-1, _text(e.stdout), _text(e.stderr), timed_out=True)
        return ExecResult(r.returncode, r.stdout, r.stderr)

    def close(self) -> None:
        pass


def _text(b) -> str:
    return b.decode(errors="replace") if isinstance(b, bytes) else (b or "")


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def image_exists(image: str = IMAGE) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0


def build_image(image: str = IMAGE) -> None:
    r = subprocess.run(["docker", "build", "-q", "-t", image, str(DOCKERFILE_DIR)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SandboxError(f"docker build failed:\n{r.stderr[-2000:]}")


class DockerSandbox:
    """One long-lived container per run; every command is a `docker exec` into it.

    Keeping one container (instead of one per command) makes commands fast and lets background
    state like a half-trained model on disk survive between commands, just as in a normal shell.
    """

    def __init__(self, workspace: str | Path, image: str = IMAGE, cpus: float = 2,
                 memory: str = "4g", pids: int = 256, network: bool = False,
                 readonly_dirs: tuple[str, ...] = ("data",)):
        self.workspace = Path(workspace).resolve()
        self.image = image
        self.memory = memory
        self.name = f"agent-sbx-{uuid.uuid4().hex[:10]}"
        args = ["docker", "run", "-d", "--rm", "--name", self.name,
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--read-only", "--tmpfs", "/tmp:rw,size=512m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--cpus", str(cpus), "--memory", memory, "--memory-swap", memory,
                "--pids-limit", str(pids),
                "-v", f"{self.workspace}:/workspace:rw", "-w", "/workspace"]
        if not network:
            args += ["--network", "none"]
        for d in readonly_dirs:
            if (self.workspace / d).is_dir():
                args += ["-v", f"{self.workspace / d}:/workspace/{d}:ro"]
        r = subprocess.run(args + [image, "sleep", "infinity"], capture_output=True, text=True)
        if r.returncode != 0:
            raise SandboxError(f"could not start sandbox: {r.stderr.strip()}")
        self.closed = False
        self._check_mount()

    def _check_mount(self) -> None:
        """Make sure the container sees the real workspace. If the folder is not shared with the
        Docker VM (Colima shares only your home folder by default), Docker silently mounts an
        EMPTY folder instead: every 'secret file is missing' check would then pass for the wrong
        reason, and the agent's work would vanish. So prove the mount with a marker file."""
        marker = self.workspace / f".mount-check-{self.name}"
        marker.write_text(self.name)
        try:
            r = subprocess.run(["docker", "exec", self.name, "cat", f"/workspace/{marker.name}"],
                               capture_output=True, text=True)
        finally:
            marker.unlink(missing_ok=True)
        if r.stdout.strip() != self.name:
            self.close()
            raise SandboxError(f"{self.workspace} is not visible inside the container. With "
                               "Colima, keep workspaces under your home folder.")

    def exec(self, command: str, timeout: int) -> ExecResult:
        # `timeout -s KILL` runs INSIDE the container: killing only the docker client on the Mac
        # would leave the command running in there, still using CPU.
        inner = f"timeout -s KILL {int(timeout)} bash -c {shlex.quote(command)}"
        t0 = time.perf_counter()
        try:
            r = subprocess.run(["docker", "exec", self.name, "bash", "-c", inner],
                               capture_output=True, text=True, timeout=timeout + 15)
        except subprocess.TimeoutExpired as e:
            return ExecResult(-1, _text(e.stdout), _text(e.stderr), timed_out=True)
        stderr = r.stderr
        # Exit 137 = SIGKILL. From our timeout if the full time was used, else from the kernel
        # because the container hit its memory ceiling. Say which, so the model can react.
        timed_out = r.returncode == 137 and time.perf_counter() - t0 >= timeout - 0.5
        if r.returncode == 137 and not timed_out:
            stderr += f"\n[killed: the sandbox's {self.memory} memory limit was probably hit]"
        return ExecResult(r.returncode, r.stdout, stderr, timed_out)

    def close(self) -> None:
        if not self.closed:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

