import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


LAUNCH = Path(__file__).resolve().parents[1] / "tools" / "launch.py"
PYTHON = os.path.abspath(sys.executable)


def launch(*args, env=None, cwd=None):
    return subprocess.run(
        [PYTHON, str(LAUNCH), *args],
        text=True,
        capture_output=True,
        env=env,
        cwd=cwd,
    )


def fake_slurm(tmp_path, name):
    binary = tmp_path / name
    program = (
        "import json, os, sys\n"
        "print(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(), "
        "'marker': os.environ['MARKER']}))\n"
    )
    binary.write_text("#!/bin/sh\n" + shlex.join(["exec", PYTHON, "-c", program]) + ' "$@"\n')
    binary.chmod(0o755)
    return {**os.environ, "PATH": str(tmp_path), "MARKER": "inherited"}


def test_local_runs_script_with_args_environment_cwd_and_exit(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], os.getcwd(), os.environ['MARKER']]))\n"
        "sys.exit(17)\n"
    )
    result = launch(
        "local", "--", str(script), "a b", "--set", "x=$HOME; echo bad",
        env={**os.environ, "MARKER": "yes"}, cwd=tmp_path,
    )
    assert result.returncode == 17
    assert json.loads(result.stdout) == [
        ["a b", "--set", "x=$HOME; echo bad"], str(tmp_path), "yes"
    ]


def test_local_treats_dash_prefixed_script_as_a_filename(tmp_path):
    (tmp_path / "-V").write_text("print('script ran')\n")
    result = launch("local", "--", "-V", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "script ran\n"


def test_srun_passes_argv_directly(tmp_path):
    env = fake_slurm(tmp_path, "srun")
    result = launch(
        "srun", "-w", "tesla-a101", "-p", "hiperf", "--mem=40G",
        "-t", "2", "--qos=normal", "--nodes=2", "--", "tools/train.py",
        "a b.py", "--set", "x=$(false); 'quoted'", env=env, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data == {
        "args": [
            "--nodes=1", "--ntasks=1", "-w", "tesla-a101", "-p", "hiperf",
            "--mem=40G", "-t", "2", "--qos=normal", "--nodes=2", "--", PYTHON,
            "-u", "--", "tools/train.py", "a b.py", "--set", "x=$(false); 'quoted'",
        ],
        "cwd": str(tmp_path),
        "marker": "inherited",
    }


def test_srun_preserves_standalone_colon_without_exposing_it_to_slurm(tmp_path):
    env = fake_slurm(tmp_path, "srun")
    script = tmp_path / "print args.py"
    script.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    script_args = ["before", ":", "$(false); 'after'"]
    result = launch("srun", "--", str(script), *script_args, env=env)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)["args"]
    assert ":" not in args
    assert args[3:5] == ["/bin/sh", "-c"]
    completed = subprocess.run(args[3:], env=env, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == script_args


def test_sbatch_wrap_round_trip_and_no_execution_on_submit(tmp_path):
    env = fake_slurm(tmp_path, "sbatch")
    output = tmp_path / "executed"
    script = tmp_path / "script with space.py"
    script.write_text(
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(output)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    script_args = ["a b", "$(touch nope); 'x'", "--set", "key=value with space"]
    result = launch(
        "sbatch", "--chdir", str(tmp_path), "--gres=gpu:1", "--nice=100", "--",
        str(script), *script_args, env=env, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)["args"]
    assert args[:2] == ["--nodes=1", "--ntasks=1"]
    # The generated wrap must precede user flags: a trailing option missing a
    # value must not consume it and leave sbatch reading a script from stdin.
    assert args[3:] == ["--chdir", str(tmp_path), "--gres=gpu:1", "--nice=100"]
    assert not output.exists()
    wrap = args[2].removeprefix("--wrap=")
    assert shlex.split(wrap) == ["exec", PYTHON, "-u", "--", str(script), *script_args]
    completed = subprocess.run(["/bin/sh", "-c", wrap], cwd=tmp_path, env=env)
    assert completed.returncode == 0
    assert json.loads(output.read_text()) == script_args
    assert not (tmp_path / "nope").exists()


@pytest.mark.parametrize("mode", ["srun", "sbatch"])
def test_missing_slurm_never_runs_script(tmp_path, mode):
    marker = tmp_path / "ran"
    script = tmp_path / "script.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\n")
    result = launch(mode, "--", str(script), env={**os.environ, "PATH": str(tmp_path)})
    assert result.returncode == 127
    assert "cannot execute" in result.stderr
    assert not marker.exists()


def test_unexecutable_slurm_returns_126(tmp_path):
    binary = tmp_path / "srun"
    binary.write_text("not executable")
    result = launch("srun", "--", "script.py", env={**os.environ, "PATH": str(tmp_path)})
    assert result.returncode == 126


@pytest.mark.parametrize("mode", ["srun", "sbatch"])
def test_slurm_failure_is_propagated_without_local_execution(tmp_path, mode):
    binary = tmp_path / mode
    binary.write_text("#!/bin/sh\nexit 17\n")
    binary.chmod(0o755)
    script = tmp_path / "script.py"
    script.write_text("from pathlib import Path\nPath('started').touch()\n")
    result = launch(mode, "--", str(script), env={**os.environ, "PATH": str(tmp_path)}, cwd=tmp_path)
    assert result.returncode == 17
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("mode", ["local", "srun", "sbatch"])
def test_dry_run_prints_safe_command_without_execution(tmp_path, mode):
    result = launch(
        "--dry-run", mode, "--", "script name.py", "x=';$(bad)",
        env={**os.environ, "PATH": str(tmp_path)},
    )
    assert result.returncode == 0
    argv = shlex.split(result.stdout)
    command = [PYTHON, "-u", "--", "script name.py", "x=';$(bad)"]
    if mode == "local":
        assert argv == command
    elif mode == "srun":
        assert argv == ["srun", "--nodes=1", "--ntasks=1", "--", *command]
    else:
        assert argv[:3] == ["sbatch", "--nodes=1", "--ntasks=1"]
        assert shlex.split(argv[3].removeprefix("--wrap=")) == ["exec", *command]


@pytest.mark.parametrize("args", [
    (), ("--dry-run",), ("bad", "--", "x.py"), ("local", "x.py"),
    ("local", "--"), ("local", "-p", "foo", "--", "x.py"),
    ("sbatch", "--wrap=bad", "--", "x.py"),
    ("sbatch", "--wrap", "bad", "--", "x.py"),
    ("sbatch", "--wr=bad", "--", "x.py"),
    ("sbatch", "--wra", "bad", "--", "x.py"),
])
def test_invalid_invocations(args):
    result = launch(*args)
    assert result.returncode == 2
    assert "launch.py:" in result.stderr


def test_help_and_slurm_help_are_separate(tmp_path):
    result = launch("--help")
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    env = fake_slurm(tmp_path, "srun")
    result = launch("srun", "--help", "--", "script.py", env=env)
    assert json.loads(result.stdout)["args"][2] == "--help"
