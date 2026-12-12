"""Execute container payloads locally, translating bind paths (no gate stubs)."""
import os
import subprocess
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    assert args.pop(0) == "exec"
    binds = []
    cwd = None
    while args[0].startswith("--"):
        option = args.pop(0)
        if option == "--bind":
            host, target, *mode = args.pop(0).split(":")
            binds.append((target, host))
            if target in ("/feature-cache", "/stage2-grant.json", "/workspace/offshore-dl"):
                assert mode == ["ro"]
        elif option == "--pwd":
            cwd = args.pop(0)
        else:
            assert option in ("--no-home", "--cleanenv")
    assert Path(args.pop(0)).is_file()

    def translate(text):
        for target, host in sorted(binds, key=lambda row: -len(row[0])):
            text = text.replace(target, host)
        return text

    assert args.pop(0) == "env"
    env = {
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "FAKE_SCIENCE_SENTINEL": os.environ["FAKE_SCIENCE_SENTINEL"],
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    while "=" in args[0]:
        name, value = args.pop(0).split("=", 1)
        env[name] = translate(value)
    args = [translate(value) for value in args]
    if args[0] == "python":
        args[0] = sys.executable
        if os.environ.get("FAKE_PYTHON_39") and "-c" in args and "sys.version_info" in args[-1]:
            # Exercise the actual version predicate with a 3.9 runtime report.
            args[-1] = args[-1].replace("import sys;", "import sys; sys.version_info = (3, 9);")
    stdin = translate(sys.stdin.read()) if args[:2] == ["bash", "-s"] else None
    result = subprocess.run(args, input=stdin, text=True, cwd=translate(cwd), env=env, timeout=120, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
