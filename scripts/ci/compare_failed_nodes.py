#!/usr/bin/env python3
"""Compare pytest failures at HEAD with the inherited-failure baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


DEFAULT_BASELINE = Path("tests/baselines/inherited_failures.txt")
HELP_EPILOG = (
    "Set rule:\n"
    "  new = head_failed - baseline\n"
    "  resolved = baseline - head_failed\n"
    "  still = baseline & head_failed\n"
    "Total counts are never compared as a pass criterion.\n\n"
    "Exit codes:\n"
    "  0: no new failures and every resolved node is declared\n"
    "  1: any new node, or any resolved node not explicitly declared\n"
    "  2: invalid CLI usage or unreadable/malformed input\n\n"
    "CI supplies --declare-resolved from the resolved-nodes: block in the PR description."
)


class InputError(Exception):
    pass


def read_node_list(path: Path, *, missing_message: str) -> set[str]:
    try:
        contents = path.read_text()
    except FileNotFoundError:
        raise InputError(missing_message) from None
    except OSError as error:
        raise InputError(f"Could not read {path}: {error}") from None
    return {
        line
        for raw_line in contents.splitlines()
        if (line := raw_line.strip()) and not line.startswith("#")
    }


def node_id_from_testcase(testcase: ET.Element) -> str:
    classname = testcase.attrib["classname"]
    name = testcase.attrib["name"]
    parts = classname.split(".")
    module_index = next(
        index for index, part in enumerate(parts) if part.startswith("test_")
    )
    path = "/".join(parts[: module_index + 1]) + ".py"
    return "::".join([path, *parts[module_index + 1 :], name])


def read_failed_nodes(path: Path) -> set[str]:
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError:
        raise InputError(f"JUnit XML file does not exist: {path}") from None
    except OSError as error:
        raise InputError(f"Could not read JUnit XML {path}: {error}") from None
    except ET.ParseError as error:
        raise InputError(f"Could not parse JUnit XML {path}: {error}") from None
    return {
        node_id_from_testcase(testcase)
        for testcase in root.iter("testcase")
        if testcase.find("failure") is not None or testcase.find("error") is not None
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--junitxml",
        type=Path,
        required=True,
        help="Pytest JUnit XML at HEAD",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help=f"Inherited failed-node baseline (default: {DEFAULT_BASELINE})",
    )
    parser.add_argument(
        "--declare-resolved",
        type=Path,
        help="File of intentionally resolved node IDs; comments and blank lines are ignored",
    )
    parser.add_argument(
        "--allow-resolved",
        action="append",
        default=[],
        metavar="NODE",
        help="Declare one intentionally resolved node ID; repeat as needed",
    )
    parser.add_argument(
        "--format",
        choices=("human", "json"),
        default="human",
        help="Report format (default: human)",
    )
    return parser


def print_node_list(label: str, nodes: set[str]) -> None:
    ordered_nodes = sorted(nodes)
    print(f"{label}: {len(ordered_nodes)}")
    if not ordered_nodes:
        print("  (none)")
        return
    for node in ordered_nodes:
        print(f"  {node}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        baseline = read_node_list(
            args.baseline,
            missing_message=(
                f"Baseline file does not exist: {args.baseline}. "
                "Create the committed inherited-failure baseline before running this gate."
            ),
        )
        head_failed = read_failed_nodes(args.junitxml)
        allowed_resolved = set(args.allow_resolved)
        if args.declare_resolved is not None:
            allowed_resolved.update(
                read_node_list(
                    args.declare_resolved,
                    missing_message=(
                        "Resolved declaration file does not exist: "
                        f"{args.declare_resolved}"
                    ),
                )
            )
    except InputError as error:
        parser.error(str(error))

    new = head_failed - baseline
    resolved = baseline - head_failed
    still = baseline & head_failed
    declared_resolved = resolved & allowed_resolved
    undeclared_resolved = resolved - declared_resolved
    gate_failed = bool(new or undeclared_resolved)

    if args.format == "json":
        report = {
            "status": "fail" if gate_failed else "pass",
            "counts": {
                "baseline": len(baseline),
                "head": len(head_failed),
                "still": len(still),
                "new": len(new),
                "resolved": len(resolved),
                "declared_resolved": len(declared_resolved),
                "undeclared_resolved": len(undeclared_resolved),
            },
            "new": sorted(new),
            "resolved": sorted(resolved),
            "still": sorted(still),
            "declared_resolved": sorted(declared_resolved),
            "undeclared_resolved": sorted(undeclared_resolved),
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1 if gate_failed else 0

    print(f"Baseline failed nodes: {len(baseline)}")
    print(f"HEAD failed nodes: {len(head_failed)}")
    print(f"Still inherited failures: {len(still)}")
    print_node_list("New failures", new)
    print_node_list("Resolved inherited failures", resolved)
    print(f"Declared resolved failures: {len(declared_resolved)}")
    print(f"Undeclared resolved failures: {len(undeclared_resolved)}")
    if new:
        print(
            "Action: Fix the new failures before merging; do not add them to the "
            "inherited baseline."
        )
    if undeclared_resolved:
        print(
            "Action: Declare intentional resolutions with --allow-resolved or "
            "--declare-resolved, then update the baseline in the same PR."
        )
        print("CI supplies declarations from a resolved-nodes: block in the PR description.")
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
