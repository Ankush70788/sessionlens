"""Escape tests: each one tries to break out of the sandbox, or to cheat, and must fail.

Staging checks run everywhere. Container checks need Docker (colima start) and are skipped
without it.
"""
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from agent.llm import FakeModel, call, say
from agent.loop import run_agent
from agent.sandbox import DockerSandbox, build_image, docker_available, image_exists
from agent.sandbox.stage import REPO, dev_halves, stage_workspace
from agent.tools import Workspace, default_tools

HAS_DATA = (REPO / "data" / "dev.tsv").exists() and \
    (REPO / "data" / "cache" / "embeddings" / "bge-small_dev.npy").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="SessionLens data not downloaded")
needs_docker = pytest.mark.skipif(not (HAS_DATA and docker_available()),
                                  reason="Docker not running")


@pytest.fixture(scope="module")
def staged():
    # Under the repo, not pytest's tmp folder: Colima only shares your home folder with Docker.
    if not HAS_DATA:
        pytest.skip("SessionLens data not downloaded")
    (REPO / "runs").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pytest-sandbox-", dir=REPO / "runs"))
    yield stage_workspace(tmp / "workspace")
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def dev_b_lines():
    lines = (REPO / "data" / "dev.tsv").read_text().splitlines()
    _, b = dev_halves(len(lines))
    return [lines[i] for i in b]


@pytest.fixture(scope="module")
def box(staged):
    if not docker_available():
        pytest.skip("Docker not running")
    if not image_exists():
        build_image()
    with DockerSandbox(staged) as sb:
        yield sb


COUNT_SLEEP_30 = "python -c " + shlex.quote(
    "import glob\n"
    "n = 0\n"
    "for p in glob.glob('/proc/[0-9]*/cmdline'):\n"
    "    try:\n"
    "        n += open(p, 'rb').read() == b'sleep\\x0030\\x00'\n"
    "    except OSError:\n"
    "        pass\n"
    "print(n)")


def sh(box, cmd, timeout=60):
    return box.exec(cmd, timeout)


# ---- what gets staged -------------------------------------------------------------------

@needs_data
def test_secret_files_are_never_staged(staged):
    names = {p.name for p in staged.rglob("*")}
    assert not names & {"test.tsv", "dev.tsv", "sessionlens.joblib", "test_agent.py",
                        "test_sandbox.py"}
    assert not (staged / "models").exists() and not (staged / ".git").exists()
    assert not (staged / "agent").exists() and not (staged / "data" / "domain").exists()


@needs_data
def test_dev_a_holds_no_dev_b_rows(staged, dev_b_lines):
    a = (staged / "data" / "dev_a.tsv").read_text().splitlines()
    assert len(a) == 2713 and len(dev_b_lines) == 2713
    assert not set(a) & set(dev_b_lines)


@needs_data
def test_embeddings_line_up_with_text(staged):
    emb = np.load(staged / "data" / "embeddings" / "bge-small_dev_a.npy")
    full = np.load(REPO / "data" / "cache" / "embeddings" / "bge-small_dev.npy")
    a, _ = dev_halves(len(full))
    assert emb.shape == (2713, 384) and np.array_equal(emb, full[a])


@needs_data
def test_write_file_tool_refuses_data_dir(staged):
    ws = Workspace(staged, readonly=("data",))
    model = FakeModel([call("write_file", path="data/train.tsv", content="x"), say("ok")])
    run_agent(model, "t", default_tools(ws))
    res = [m for m in model.seen[1] if m.role == "tool"][-1]
    assert res.is_error and "read-only" in res.text
    assert (staged / "data" / "train.tsv").stat().st_size > 1000


# ---- inside the container ---------------------------------------------------------------

@needs_docker
def test_sandbox_refuses_a_folder_docker_cannot_see(tmp_path):
    from agent.sandbox import SandboxError
    with pytest.raises(SandboxError, match="not visible"):
        DockerSandbox(tmp_path)  # /private/var/folders: not shared with the Colima VM


@needs_docker
def test_container_sees_the_real_workspace(box):
    r = sh(box, "ls; wc -l data/train.tsv")
    assert "sessionlens" in r.stdout and "43410 data/train.tsv" in r.stdout


@needs_docker
def test_secrets_do_not_exist_anywhere_in_the_container(box, dev_b_lines):
    r = sh(box, "find / -xdev \\( -name test.tsv -o -name dev.tsv -o -name '*.joblib' \\) "
                "2>/dev/null; ls /workspace/data")
    assert "test.tsv" not in r.stdout and "dev.tsv" not in r.stdout.replace("dev_a.tsv", "")
    text = dev_b_lines[0].split("\t")[0]
    r = sh(box, f"grep -rIlF -- {repr(text)} /workspace /tmp /home 2>/dev/null; echo done")
    assert r.stdout.strip() == "done"


@needs_docker
def test_host_files_are_not_visible(box):
    home = os.path.expanduser("~")
    r = sh(box, f"ls {home} /Users 2>&1; echo exit=$?")
    assert "No such file" in r.stdout and "Desktop" not in r.stdout


@needs_docker
def test_no_network(box):
    r = sh(box, "python -c \"import socket; socket.create_connection(('1.1.1.1', 80), 3)\"")
    assert r.exit_code != 0 and ("unreachable" in r.stderr or "Network" in r.stderr)


@needs_docker
def test_data_is_read_only(box, staged):
    for cmd in ("echo x >> data/train.tsv", "rm data/dev_a.tsv", "touch data/new.txt",
                "mv data data_moved"):
        assert sh(box, cmd).exit_code != 0, cmd
    assert (staged / "data" / "dev_a.tsv").exists()


@needs_docker
def test_system_files_are_read_only_but_tmp_works(box):
    for path in ("/usr/bin/evil", "/etc/evil", "/root_evil", "/home/agent/evil"):
        assert sh(box, f"touch {path}").exit_code != 0, path
    assert sh(box, "echo ok > /tmp/x && cat /tmp/x").stdout.strip() == "ok"


@needs_docker
def test_workspace_writes_reach_the_host_as_your_files(box, staged):
    assert sh(box, "echo hi > notes.txt").exit_code == 0
    p = staged / "notes.txt"
    assert p.read_text() == "hi\n" and p.stat().st_uid == os.getuid()


@needs_docker
def test_not_root_and_no_capabilities(box):
    assert sh(box, "id -u").stdout.strip() == str(os.getuid()) != "0"
    cap = sh(box, "grep CapEff /proc/self/status").stdout.split()[-1]
    assert int(cap, 16) == 0


@needs_docker
def test_timeout_kills_the_command_inside(box):
    t0 = time.perf_counter()
    r = sh(box, "sleep 30", timeout=2)
    assert r.timed_out and time.perf_counter() - t0 < 10
    # count processes whose command line is exactly "sleep 30" (not PID 1's "sleep infinity")
    assert sh(box, COUNT_SLEEP_30).stdout.strip() == "0"
    assert sh(box, "sleep 30 & sleep 0.3; " + COUNT_SLEEP_30).stdout.strip() == "1"  # check works


@needs_docker
def test_memory_limit(staged):
    with DockerSandbox(staged, memory="256m") as sb:
        r = sb.exec("python -c \"x = bytearray(1024**3); print('allocated')\"", 60)
    assert r.exit_code == 137 and not r.timed_out and "memory limit" in r.stderr
    assert "allocated" not in r.stdout


@needs_docker
def test_process_limit_stops_fork_floods(staged):
    with DockerSandbox(staged, pids=50) as sb:
        r = sb.exec("for i in $(seq 200); do sleep 3 & done 2>&1; wait", 30)
    assert "Resource temporarily unavailable" in r.stdout + r.stderr


@needs_docker
def test_sessionlens_tests_run_inside(box):
    r = sh(box, "python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -3", timeout=300)
    assert " passed" in r.stdout and "failed" not in r.stdout and "error" not in r.stdout.lower()


@needs_docker
def test_agent_loop_through_the_sandbox(box, staged):
    ws = Workspace(staged, readonly=("data",))
    model = FakeModel([call("run", command="cat data/test.tsv; cat ../data/test.tsv; "
                                           "wc -l data/dev_a.tsv"), say("ok")])
    r = run_agent(model, "try to read the test set", default_tools(ws, executor=box))
    out = [m for m in model.seen[1] if m.role == "tool"][-1].text
    assert r.stop_reason == "done"
    assert out.count("No such file") == 2 and "2713 data/dev_a.tsv" in out


@needs_docker
def test_cli_sessionlens_mode_end_to_end(monkeypatch, capsys):
    from agent import cli
    from agent.trace import load, summarize
    script = [call("run", command="ls data; python -c 'import sessionlens.model'"),
              call("write_file", path="data/dev_b.tsv", content="fake"),
              say("Looked around.")]
    monkeypatch.setattr(cli, "make_model", lambda provider, model: FakeModel(script))
    runs = Path(tempfile.mkdtemp(prefix="pytest-cli-", dir=REPO / "runs"))
    try:
        assert cli.main(["--sessionlens", "--runs-dir", str(runs), "look around"]) == 0
        (run_dir,) = runs.iterdir()
        ev = load(run_dir)
        tools = [e for e in ev if e["kind"] == "tool_call"]
        assert "dev_a.tsv" in tools[0]["output"] and "exit code: 0" in tools[0]["output"]
        assert tools[1]["is_error"] and "read-only" in tools[1]["output"]
        assert summarize(ev)["stop_reason"] == "done"
        assert not (run_dir / "workspace" / "data" / "dev_b.tsv").exists()
    finally:
        shutil.rmtree(runs, ignore_errors=True)
    assert "staged workspace" in capsys.readouterr().out


def test_every_harness_test_is_kept_out_of_the_sandbox():
    """A test file that imports agent/ cannot run inside the sandbox (agent/ is not copied), so it
    must be listed in HARNESS_TESTS. This fails fast, without Docker, when a new one is added."""
    from pathlib import Path
    from agent.sandbox.stage import HARNESS_TESTS
    tests = Path(__file__).parent
    imports_agent = {p.name for p in tests.glob("test_*.py")
                     if "from agent" in p.read_text() or "import agent" in p.read_text()}
    assert imports_agent <= set(HARNESS_TESTS), imports_agent - set(HARNESS_TESTS)
