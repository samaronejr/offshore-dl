"""Inject factory faults into the real segmented subprocess fixture."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

from offshore_dl.training import stage1_segments as segments
from tests import stage1_final_segments_qa as qa


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--factory-fault', default='none')
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    root_parser = argparse.ArgumentParser(add_help=False)
    root_parser.add_argument('--root', type=Path, required=True)
    roots, _ = root_parser.parse_known_args(remaining)
    root = Path(roots.root)
    root.mkdir(parents=True, exist_ok=True)

    def record(name: str) -> None:
        with (root / 'factory-work.jsonl').open('a') as stream:
            _ = stream.write(name + '\n')

    original_driver = segments.run_segmented_stage1

    def driver(*args, **kwargs):
        original_factory = kwargs['final_input']
        request = args[5]

        def factory(hpo: segments.SegmentResult):
            record('factory')
            if options.factory_fault == 'SegmentPause':
                raise segments.SegmentPause(hpo.cursor.kind, hpo.sequence)
            if options.factory_fault == 'stop_event':
                request.stop_event.set()
            errors = {'RuntimeError': RuntimeError, 'ValueError': ValueError,
                      'KeyboardInterrupt': KeyboardInterrupt}
            if options.factory_fault in errors:
                raise errors[options.factory_fault]('injected_factory_failure')
            return original_factory(hpo)

        return original_driver(*args, **{**kwargs, 'final_input': factory})

    def observed(name, original):
        def call(*args, **kwargs):
            record(name)
            return original(*args, **kwargs)
        return call

    with ExitStack() as stack:
        for name in ('read_latest', 'restore_working_db', 'run_stage1_final_phase'):
            _ = stack.enter_context(patch.object(segments, name, observed(name, getattr(segments, name))))
        _ = stack.enter_context(patch.object(segments, 'run_segmented_stage1', driver))
        return qa.main()


if __name__ == '__main__':
    raise SystemExit(main())
