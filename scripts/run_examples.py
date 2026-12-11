#!/usr/bin/env python3
"""
Run bluemira example files in sequence. Exit with code 1 if any errors.

This will recursively search for python files within a given directory,
and run them in sequence. It will report which ran without error, and
which failed.

By default, this script will disable plot/CAD display windows. The idea
being that this script will mostly be automatically run in a
non-interactive shell.
"""

import os
import re
import sys
from argparse import ArgumentParser
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import matplotlib as mpl
import matplotlib.pyplot as plt

from bluemira.base.file import get_bluemira_path

BANNER = "\n" + "-" * 72 + "\n| {}\n" + "-" * 72 + "\n"
EXAMPLES_ROOT = os.path.normpath(get_bluemira_path("examples", subfolder=""))
EXCLUDE_PATTERNS = ["convert_py_to_ipynb"]


@dataclass
class Args:
    """Command line arguments."""

    examples_dir: str
    exclude_pattern: list[str]
    plotting_on: bool


def parse_args(sys_args: list[str]) -> Args:
    """Parse command line arguments

    Returns
    -------
    :
        Parsed arguments
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--examples-dir",
        default=EXAMPLES_ROOT,
        help=f"the directory in which to look for examples (default: {EXAMPLES_ROOT})",
    )
    parser.add_argument(
        "-e",
        "--exclude-pattern",
        action="append",
        default=EXCLUDE_PATTERNS,
        help=(
            "do not run example files that contain this regex pattern. "
            "This argument may be used more than once"
        ),
    )
    parser.add_argument(
        "--plotting-on",
        action="store_true",
        default=False,
        help="enable interactive plotting windows",
    )
    args = parser.parse_args(sys_args)
    return Args(**vars(args))


def find_python_files(examples_dir: str, exclude_patterns: list[str]) -> list[str]:
    """Glob for Python files in the given directory.

    Returns
    -------
    :
        Python paths in directory
    """
    return sorted([
        path
        for path in Path(examples_dir).rglob("*.py")
        if not any(re.search(p, str(path)) for p in exclude_patterns)
    ])


def run_example(file_path: str) -> bool:
    """Run the given Python file

    Returns
    -------
    :
        True if no errors, else False.
    """
    source = Path(file_path).read_text()
    try:
        exec(compile(source, file_path, "exec"), globals())  # noqa: S102
    except SystemExit as e:
        if e.code is None or e.code == 0:
            print(f"Skipped {file_path}", flush=True)
            return True
        print(f"{file_path}: exited with {e.code}", file=sys.stderr)
        return False
    except Exception as e:  # noqa: BLE001
        print(e, file=sys.stderr)
        return False
    finally:
        plt.close("all")
    return True


def run_examples(
    example_files: list[str], *, plotting_on: bool = False
) -> list[tuple[str, bool]]:
    """
    Run the given example files.

    Returns
    -------
    :
        The list of examples run, along with a boolean indicating
        whether there were any errors when running the example (True
        indicating no errors, and False the opposite).
    """
    if not plotting_on:
        mpl.use("Agg")
        # Disable CAD viewer by mocking out the API's displayer.
        # Note that if we use a new CAD backend, this must be changed.
        with suppress(ImportError):
            mock.patch("bluemira.codes._polyscope.ps").start()
        for _name in (
            "bluemira.codes.cadapi._freecad.api.show_cad",
            "bluemira.codes.cadapi._cadquery.show_cad",
            "bluemira.codes._geometryapi.show_cad",
        ):
            with suppress(ImportError, AttributeError):
                mock.patch(_name).start()

    failed = []
    for example in example_files:
        display_path = Path(example).relative_to(args.examples_dir)
        print(BANNER.format(display_path), flush=True)
        result = run_example(example)
        # Flush stdout so we don't get un-flushed output from previous
        # examples under this example's banner
        sys.stdout.flush()
        failed.append((display_path, result))
    return failed


if __name__ == "__main__":
    # Make external_code example run
    sys.path.insert(0, str(Path(Path(__file__).parent.parent, "examples", "codes")))

    args = parse_args(sys.argv[1:])
    example_py_files = find_python_files(args.examples_dir, args.exclude_pattern)
    if not example_py_files:
        print(f"found no python files in '{args.examples_dir}'.")
        sys.exit(1)

    results = run_examples(example_py_files, plotting_on=args.plotting_on)
    print("\nExamples run:")
    print("-------------")
    for example, result in results:
        print(f"{'✔️' if result else '❌'} {example}")
    sys.exit(not all(r[1] for r in results))
