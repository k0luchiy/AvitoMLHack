"""Launch a Python script locally or through Slurm without a local fallback."""

import os
import shlex
import sys


USAGE = """\
Usage: launch.py [--dry-run] {local,srun,sbatch} [SLURM OPTIONS] -- SCRIPT [ARGS...]

Options before the mode belong to the launcher; options after it are passed
unchanged to Slurm. local accepts no Slurm options. sbatch --wrap is reserved.
Slurm options are not parsed or validated here; use their unambiguous forms.
--dry-run prints the command without executing it.
"""


def main():
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0

    dry_run = bool(args and args[0] == "--dry-run")
    if dry_run:
        args = args[1:]
    if not args or args[0] not in ("local", "srun", "sbatch"):
        return error("expected mode local, srun or sbatch")
    mode, *args = args
    if "--" not in args:
        return error("expected -- before the Python script")
    separator = args.index("--")
    options, script = args[:separator], args[separator + 1 :]
    if not script or not script[0]:
        return error("expected a Python script after --")
    if mode == "local" and options:
        return error("local does not accept Slurm options")
    if mode == "sbatch" and any(
        option.split("=", 1)[0] in ("--wr", "--wra", "--wrap") for option in options
    ):
        return error("sbatch --wrap is reserved by the launcher")

    command = [os.path.abspath(sys.executable), "-u", "--", *script]
    if mode == "srun":
        # srun treats a standalone colon as a heterogeneous-job separator even
        # after --. Hide it inside a single, shell-quoted command when needed.
        if ":" in script:
            command = ["/bin/sh", "-c", shlex.join(["exec", *command])]
        command = ["srun", "--nodes=1", "--ntasks=1", *options, "--", *command]
    elif mode == "sbatch":
        command = [
            "sbatch",
            "--nodes=1",
            "--ntasks=1",
            # Do not let a user option with a missing value consume --wrap:
            # without --wrap, sbatch could read an unrelated script from stdin.
            "--wrap=" + shlex.join(["exec", *command]),
            *options,
        ]

    if dry_run:
        print(shlex.join(command))
        return 0
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        print(f"launch.py: cannot execute {command[0]}: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 126


def error(message):
    print(f"launch.py: {message}\n{USAGE}", file=sys.stderr, end="")
    return 2


if __name__ == "__main__":
    sys.exit(main())
