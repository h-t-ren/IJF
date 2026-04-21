from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PRE_MODEL_SCRIPTS = [
    "figure2.py",
    "figure3.py",
    "figure4.py",
    "table_A1-A4.py",
]

POST_MODEL_SCRIPTS = [
    "figure5.py",
    "figure6.py",
    "figure7.py",
    "figure8.py",
]

CLI_FLAG_ALIASES = {
    "no_show": "--no-show",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the figure and table scripts in sequence."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run all scripts without opening interactive figure windows.",
    )
    return parser.parse_args()


def _is_truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def normalize_cli_args(argv: list[str]) -> list[str]:
    normalized: list[str] = []
    for raw_arg in argv:
        key, separator, value = raw_arg.partition("=")
        normalized_flag = CLI_FLAG_ALIASES.get(key.strip().lower())
        if not separator or normalized_flag is None:
            normalized.append(raw_arg)
            continue
        if _is_truthy(value):
            normalized.append(normalized_flag)
    return normalized


def run_script(
    base_dir: Path,
    script_name: str | Path,
    child_env: dict[str, str],
    no_show: bool,
) -> None:
    script_rel = Path(script_name)
    script_path = base_dir / script_rel
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    command = [sys.executable, str(script_path)]
    if no_show and script_rel.name != "table_A1-A4.py":
        command.append("--no-show")

    print(f"Running: {script_rel}")
    subprocess.run(
        command,
        check=True,
        cwd=base_dir,
        env=child_env,
    )


def main() -> None:
    sys.argv = [sys.argv[0], *normalize_cli_args(sys.argv[1:])]
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    child_env = os.environ.copy()

    if args.no_show:
        child_env["MPLBACKEND"] = "Agg"

    scripts = PRE_MODEL_SCRIPTS + POST_MODEL_SCRIPTS

    for script_name in scripts:
        run_script(base_dir, script_name, child_env, args.no_show)

    print("All scripts completed.")


if __name__ == "__main__":
    main()
