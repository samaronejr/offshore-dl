"""Read-only batch authorization evidence; no scientific state is selected here.

STATE is a summary, not proof that an earlier rejection was acknowledged.
The submitter records the exact rejection records covered by an owner restart.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast

BINDING_FIELDS = ('invocation_id', 'invocation_token_sha256', 'segment_id',
                  'scheduler_job_id', 'physical_sequence', 'started_utc')


def binding_matches(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Every invocation consumer uses the same complete, nonempty binding."""
    return all(key in left and key in right and type(left[key]) is type(right[key])
               and left[key] == right[key]
               and (type(left[key]) is int and cast(int, left[key]) > 0 if key == 'physical_sequence'
                    else isinstance(left[key], str) and bool(left[key]))
               for key in BINDING_FIELDS)


# Operational counters are bounded independently of Python's arbitrary integers.
# This is a storage-format bound, not a change to the owner's allocation budget.
MAX_SEQUENCE = 2**31 - 1


def required_counter(row: Mapping[str, object], field: str, *, minimum: int = 1) -> int:
    value = row.get(field)
    if type(value) is not int or not minimum <= value <= MAX_SEQUENCE:
        raise ValueError('unresolved_segment: missing or invalid ' + field
                         + '; preserve records and obtain operator reconciliation')
    return value


def execution_ordinal(row: Mapping[str, object]) -> int:
    """Only explicit nonexecution outcomes may omit the execution counter."""
    if 'segment_sequence' not in row and row.get('disposition') in ('REJECTED', 'SKIPPED'):
        return 0
    # Bootstrap pauses and terminal/budget observations do not reserve an execution.
    if ('segment_sequence' not in row and 'invocation_id' not in row
            and 'physical_sequence' not in row and 'execution_admitted' not in row
            and row.get('disposition') in ('PAUSED', 'COMPLETE', 'FAILED')
            and type(row.get('exit_code')) is int and row.get('exit_code') in (0, 3, 5)
            and 'checkpoint_before' in row and 'checkpoint_after' in row
            and (row['checkpoint_before'] is None or (type(row['checkpoint_before']) is int
                 and 0 <= cast(int, row['checkpoint_before']) <= MAX_SEQUENCE))
            and type(row['checkpoint_before']) is type(row['checkpoint_after'])
            and row['checkpoint_before'] == row['checkpoint_after']):
        return 0
    return required_counter(row, 'segment_sequence')


def validate_invocation_generations(receipts: Sequence[Mapping[str, object]]) -> None:
    """One execution row per invocation, in physical reservation order.

    Rejection releases the execution ordinal, not the physical reservation, so
    the two counters need not be equal. Neither may run backwards or alias.
    """
    invocations: set[str] = set()
    physical_reservations: set[int] = set()
    generations: list[tuple[int, int]] = []
    for row in receipts:
        # Physical budget is independent of execution and binding exemptions.
        # Even an ordinal-free rejection must not alias another reservation.
        if 'physical_sequence' in row:
            reservation = required_counter(row, 'physical_sequence')
            if reservation in physical_reservations:
                raise ValueError('unresolved_segment: physical reservation reused')
            physical_reservations.add(reservation)
        # Optional observations are alternatives to one another, not licenses
        # to interpret malformed JSON scalars as matching status/signal values.
        if 'exit_code' in row and type(row['exit_code']) is not int:
            raise ValueError('unresolved_segment: invalid exit_code')
        if row.get('disposition') == 'REJECTED' and (
                'segment_sequence' in row or row.get('execution_admitted') is True
                or ('exit_code' in row and row['exit_code'] != 4)):
            raise ValueError('unresolved_segment: rejection contradicts execution evidence')
        for field in ('batch_signals', 'stop_signals'):
            if field in row:
                signals = row[field]
                if not isinstance(signals, list) or any(signal not in ('USR1', 'TERM') for signal in signals):
                    raise ValueError('unresolved_segment: invalid ' + field)
        if 'usr1_before_term' in row and type(row['usr1_before_term']) is not bool:
            raise ValueError('unresolved_segment: invalid usr1_before_term')
        if 'prestart_signal' in row and row['prestart_signal'] not in ('USR1', 'TERM'):
            raise ValueError('unresolved_segment: invalid prestart_signal')
        if 'end_observation' in row and row['end_observation'] != 'batch':
            raise ValueError('unresolved_segment: invalid end_observation')
        if ('stop_signal_received' in row and type(row['stop_signal_received']) is not bool
                and row['stop_signal_received'] not in ('USR1', 'TERM')):
            raise ValueError('unresolved_segment: invalid stop_signal_received')
        invocation = row.get('invocation_id')
        if not isinstance(invocation, str) or not invocation:
            if ('invocation_id' in row or 'execution_admitted' in row
                    or ('physical_sequence' in row and row.get('disposition') not in ('REJECTED', 'SKIPPED'))):
                raise ValueError('unresolved_segment: missing or invalid invocation_id')
            if row.get('disposition') in ('RUNNING', 'PAUSED', 'COMPLETE') and execution_ordinal(row):
                raise ValueError('unresolved_segment: execution receipt has no invocation binding')
            # Unbound bootstrap/rejection records cannot authenticate a binding.
            # Validate every counter they do carry, including batch fallbacks.
            for field in ('segment_sequence', 'physical_sequence'):
                if field in row:
                    _ = required_counter(row, field)
            continue
        if invocation in invocations:
            raise ValueError('unresolved_segment: invocation reused across execution generations')
        invocations.add(invocation)
        ordinal = execution_ordinal(row)
        physical = required_counter(row, 'physical_sequence')
        if not binding_matches(row, row):
            raise ValueError('unresolved_segment: missing or invalid invocation binding')
        if row.get('disposition') not in ('RUNNING', 'PAUSED', 'COMPLETE', 'FAILED', 'REJECTED',
                                          'LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL'):
            raise ValueError('unresolved_segment: missing or invalid disposition')
        # These fields are consumed later by lineage, after scientific execution.
        # Refuse incomplete intervals here, not during final publication.
        if 'checkpoint_before' not in row or (row['checkpoint_before'] is not None
                and (type(row['checkpoint_before']) is not int
                     or not 0 <= cast(int, row['checkpoint_before']) <= MAX_SEQUENCE)):
            raise ValueError('unresolved_segment: missing or invalid checkpoint_before')
        try:
            start = datetime.fromisoformat(cast(str, row['started_utc']))
            offset = start.utcoffset()
            if offset is None or offset.total_seconds() != 0:
                raise ValueError('not UTC')
        except ValueError as error:
            raise ValueError('unresolved_segment: invalid started_utc') from error
        if 'execution_admitted' in row and row['execution_admitted'] is not True:
            raise ValueError('unresolved_segment: invalid execution_admitted')
        if row['disposition'] in ('PAUSED', 'COMPLETE'):
            token = row.get('terminal_token')
            if (not isinstance(token, str) or not token
                    or hashlib.sha256(token.encode()).hexdigest() != row['invocation_token_sha256']):
                raise ValueError('unresolved_segment: missing or invalid terminal_token')
            if type(row.get('exit_code')) is not int or row['exit_code'] != 0:
                raise ValueError('unresolved_segment: missing or invalid exit_code')
        if row['disposition'] in ('PAUSED', 'COMPLETE', 'LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL'):
            for field in ('checkpoint_after', 'ended_utc', 'elapsed_seconds'):
                if field not in row:
                    raise ValueError('unresolved_segment: missing ' + field)
            after = row['checkpoint_after']
            elapsed = row['elapsed_seconds']
            end = row['ended_utc']
            if after is not None and (type(after) is not int or not 0 <= after <= MAX_SEQUENCE):
                raise ValueError('unresolved_segment: invalid checkpoint_after')
            unknown_end = row['disposition'] in ('LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL')
            if not (unknown_end and end is None and elapsed is None):
                if (not isinstance(end, str) or not isinstance(elapsed, (int, float))
                        or isinstance(elapsed, bool) or not math.isfinite(elapsed) or elapsed < 0):
                    raise ValueError('unresolved_segment: invalid terminal interval')
                try:
                    finish = datetime.fromisoformat(end)
                    offset = finish.utcoffset()
                    if offset is None or offset.total_seconds() != 0 or finish < start:
                        raise ValueError('invalid UTC interval')
                except (ValueError, TypeError) as error:
                    raise ValueError('unresolved_segment: invalid ended_utc') from error
        if ordinal:
            if ordinal > physical:
                raise ValueError('unresolved_segment: execution generation exceeds its physical reservation')
            generations.append((physical, ordinal))
    segment_ids = [cast(str, row['segment_id']) for row in receipts
                   if 'segment_sequence' in row and row.get('disposition') not in ('REJECTED', 'SKIPPED')
                   and isinstance(row.get('segment_id'), str)]
    if len(set(segment_ids)) != len(segment_ids):
        raise ValueError('unresolved_segment: execution segment_id reused')
    generations.sort()
    for position in range(1, len(generations)):
        p, a = generations[position - 1]
        q, b = generations[position]
        if p >= q or a >= b:
            raise ValueError('unresolved_segment: execution generations are not strictly ordered')


def reconcile_retained_claims(root: Path, state: Mapping[str, object],
                              receipts: Sequence[Mapping[str, object]],
                              reserves: Sequence[Mapping[str, object]]) -> None:
    """Compare positive history claims before any consumer authorizes work.

    Summaries may lag durable writes, never lead them. RUNNING is an open
    interval: the writer can commit LATEST and die before recording its end.
    Neither queued submissions nor duplicate reserve copies are executions.
    """
    reservations = {required_counter(row, 'physical_sequence')
                    if 'physical_sequence' in row else execution_ordinal(row)
                    for row in receipts}
    reservations.update(required_counter(row, 'physical_sequence') for row in reserves)
    used = required_counter(state, 'segments_used', minimum=0) if 'segments_used' in state else 0
    reservations.discard(0)
    high_water = max(used, max(reservations, default=0))
    if len(reservations) != high_water:
        raise ValueError('unresolved_segment: unexplained physical reservations in retained history')

    # Bootstrap writes a zero-use STATE before its optional audit receipt.
    # Positive execution history, unlike that no-execution summary, needs a writer.
    if used and 'last_segment_id' in state and not any(
            row.get('segment_id') == state['last_segment_id'] for row in receipts):
        raise ValueError('unresolved_segment: STATE writer has no retained outcome')
    timing_sequence: int | None = None
    timing_path = root / 'CHECKPOINT_TIMING.json'
    if timing_path.exists() or timing_path.is_symlink():
        try:
            timing_value = cast(object, json.loads(timing_path.read_text()))
        except (OSError, ValueError) as error:
            raise ValueError('unresolved_segment: checkpoint timing is unreadable') from error
        if not isinstance(timing_value, dict):
            raise ValueError('unresolved_segment: checkpoint timing must be an object')
        timing = cast(dict[str, object], timing_value)
        timing_sequence = required_counter(timing, 'sequence', minimum=0)
        seconds, contract = timing.get('seconds'), timing.get('contract_sha256')
        if (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
                or not math.isfinite(seconds) or seconds < 0
                or not isinstance(contract, str) or re.fullmatch(r'sha256:[0-9a-f]{64}', contract) is None):
            raise ValueError('unresolved_segment: checkpoint timing claim is invalid')
    latest_path = root / 'LATEST'
    if not latest_path.exists() and not latest_path.is_symlink():
        if (state.get('latest_sequence') is not None or timing_sequence is not None
                or any(row['disposition'] == 'COMPLETE' for row in receipts)
                or any(row.get(field) is not None for row in receipts
                       for field in ('checkpoint_before', 'checkpoint_after'))):
            raise ValueError('unresolved_segment: retained checkpoint claim has no LATEST')
        return
    try:
        latest = cast(object, json.loads(latest_path.read_text()))
        if not isinstance(latest, dict):
            # LATEST readers preserve the established ValueError refusal.
            raise ValueError('LATEST must be an object')  # noqa: TRY004
        pointer = cast(dict[str, object], latest)
        sequence = required_counter(pointer, 'sequence', minimum=0)
        # The producer writes timing only AFTER publishing LATEST. Lower timing
        # is stale and safe; a higher timing receipt asserts a missing commit.
        if timing_sequence is not None and timing_sequence > sequence:
            raise ValueError('Checkpoint timing claims a commit beyond LATEST')
        cursor_value = cast(object, json.loads(
            (root / 'checkpoints' / f'{sequence:06d}' / 'cursor.json').read_text()))
        if not isinstance(cursor_value, dict):
            # Cursor callers retain the same exception class and diagnostic.
            raise ValueError('cursor must be an object')  # noqa: TRY004
        cursor = cast(dict[str, object], cursor_value)
        if cursor.get('sequence') != sequence or cursor.get('kind') != pointer.get('kind'):
            raise ValueError('Cursor and LATEST disagree')
        # Renamed generations contain durable metadata, including orphans.
        # Comparing their claims does not adopt them: only LATEST selects work.
        # In-progress .tmp directories make no complete-bundle claim.
        checkpoint_identity: object = None
        for checkpoint in (root / 'checkpoints').iterdir():
            if not checkpoint.name.isdecimal():
                continue
            if checkpoint.is_symlink():
                raise ValueError('Checkpoint metadata must not traverse a symlink')
            manifest_value = cast(object, json.loads((checkpoint / 'manifest.json').read_text()))
            cursor_bytes = (checkpoint / 'cursor.json').read_bytes()
            retained_value = cast(object, json.loads(cursor_bytes))
            if not isinstance(manifest_value, dict) or not isinstance(retained_value, dict):
                # Preserve the checkpoint metadata ValueError contract.
                raise ValueError('Checkpoint metadata must be objects')  # noqa: TRY004
            manifest = cast(dict[str, object], manifest_value)
            retained = cast(dict[str, object], retained_value)
            if (required_counter(manifest, 'sequence', minimum=0) != int(checkpoint.name)
                    or required_counter(retained, 'sequence', minimum=0) != int(checkpoint.name)
                    or retained.get('kind') != manifest.get('kind')):
                raise ValueError('Manifest and cursor generation claims disagree')
            identity = manifest.get('identity')
            identity_transition = False
            if isinstance(identity, dict) and isinstance(checkpoint_identity, dict) and identity != checkpoint_identity:
                from offshore_dl.finalization_repair import load_finalization_repair

                repair = load_finalization_repair(root)
                identity_transition = repair is not None and repair.allows_historical_identity_pair(
                    checkpoint_identity, identity
                )
            if not isinstance(identity, dict) or (
                checkpoint_identity is not None and identity != checkpoint_identity and not identity_transition
            ):
                raise ValueError('Checkpoint identity claims disagree')
            checkpoint_identity = identity
            components = manifest.get('components')
            if not isinstance(components, list) or any(not isinstance(item, dict) for item in components):
                raise ValueError('Checkpoint component inventory is invalid')
            entries = [cast(dict[str, object], item) for item in components if item.get('name') == 'cursor.json']
            if (len(entries) != 1 or type(entries[0].get('size')) is not int
                    or entries[0]['size'] != len(cursor_bytes)
                    or entries[0].get('sha256') != 'sha256:' + hashlib.sha256(cursor_bytes).hexdigest()):
                raise ValueError('Manifest and cursor content claims disagree')
    except (OSError, ValueError) as error:
        raise ValueError('unresolved_segment: STAGE1_LATEST_GATE=failed: ' + str(error)) from error
    # This read compares retained claims only. The checkpoint store still
    # authenticates every component and expected identity before admission.
    if pointer.get('kind') != 'PUBLISHED' and any(row['disposition'] == 'COMPLETE' for row in receipts):
        raise ValueError('unresolved_segment: COMPLETE receipt requires PUBLISHED checkpoint')
    summary = state.get('latest_sequence')
    if summary is not None and (type(summary) is not int or not 0 <= summary <= sequence):
        raise ValueError('unresolved_segment: STATE checkpoint exceeds LATEST')
    executions = sorted((row for row in receipts if 'invocation_id' in row
                         and execution_ordinal(row)), key=execution_ordinal)
    for position in range(1, len(executions)):
        previous, following = executions[position - 1], executions[position]
        if previous['disposition'] != 'RUNNING' and 'checkpoint_after' in previous:
            if previous['checkpoint_after'] != following['checkpoint_before']:
                raise ValueError('unresolved_segment: successive receipt checkpoint intervals disagree')
            if ('terminal_trials_after' in previous and 'terminal_trials_before' in following
                    and previous['terminal_trials_after'] != following['terminal_trials_before']):
                raise ValueError('unresolved_segment: successive receipt trial counts disagree')
    for row in receipts:
        if 'invocation_id' not in row:
            continue
        before = row['checkpoint_before']
        after = row.get('checkpoint_after')
        owner = (row['disposition'] != 'REJECTED'
                 and row.get('segment_id') == cursor.get('segment_id')
                 and row.get('scheduler_job_id') == cursor.get('scheduler_job_id'))
        if before is not None and cast(int, before) > sequence:
            raise ValueError('unresolved_segment: receipt checkpoint_before exceeds LATEST')
        if row['disposition'] == 'RUNNING':
            continue
        if row['disposition'] == 'REJECTED' and after is not None and after != before:
            raise ValueError('unresolved_segment: rejection claims checkpoint progress')
        if after is not None and (type(after) is not int or after > sequence
                                  or (before is not None and after < cast(int, before))):
            raise ValueError('unresolved_segment: terminal checkpoint interval contradicts LATEST')
        if owner and (after != sequence or (before is not None and cast(int, before) >= sequence)):
            raise ValueError('unresolved_segment: terminal writer interval contradicts LATEST')
        if after is not None and (before is None or cast(int, before) < after):
            try:
                endpoint_value = cast(object, json.loads((root / 'checkpoints' / f'{after:06d}'
                                                         / 'cursor.json').read_text()))
            except (OSError, ValueError) as error:
                raise ValueError('unresolved_segment: terminal checkpoint is unreadable') from error
            if not isinstance(endpoint_value, dict):
                raise ValueError('unresolved_segment: terminal checkpoint cursor must be an object')
            endpoint = cast(dict[str, object], endpoint_value)
            if any(endpoint.get(field) != row.get(field)
                   for field in ('segment_id', 'scheduler_job_id')) or endpoint.get('sequence') != after:
                raise ValueError('unresolved_segment: terminal receipt and checkpoint writer disagree')
            numbers = endpoint.get('terminal_trial_numbers')
            if not isinstance(numbers, list):
                raise ValueError('unresolved_segment: terminal checkpoint trial inventory is invalid')
            if 'terminal_trials_after' in row and row['terminal_trials_after'] != len(numbers):
                raise ValueError('unresolved_segment: terminal writer trial count contradicts checkpoint')


def owner_cancelled(root: Path, receipts: Sequence[Mapping[str, object]]) -> bool:
    """A positive TERM observation needs an evaluable order or owner permission.

    A damaged second copy cannot erase cancellation, and an incompatible positive
    copy cannot silently become a walltime pause. This policy is shared by the
    batch gate and the leased CLI admission boundary. Later execution or a
    released rejection ordinal is not an acknowledgement of earlier cancellation.
    """
    for previous in receipts:
        if previous.get('disposition') == 'SKIPPED':
            continue
        job = str(previous.get('segment_id', ''))
        signals = cast(list[str], previous.get('batch_signals', previous.get('stop_signals', [])))
        marker = root / 'receipts' / ('.signals-' + job)
        ambiguous_term = False
        if marker.exists():
            try:
                observed = marker.read_text().splitlines()
            except (OSError, ValueError) as error:
                raise ValueError('unresolved_segment: signal evidence is unreadable') from error
            if observed and all(signal in ('USR1', 'TERM') for signal in observed):
                if observed[:len(signals)] == signals:
                    signals = observed
                elif 'TERM' in observed:
                    ambiguous_term = True
        # The builtin signal route creates this presence token before appending
        # the ordered copy. A failed append must not erase the positive TERM.
        if (root / 'receipts' / ('.term-' + job)).exists() and 'TERM' not in signals:
            ambiguous_term = True
        external = previous.get('disposition') == 'KILLED_EXTERNAL'
        if 'TERM' in signals:
            external = 'USR1' not in signals[:signals.index('TERM')]
        elif previous.get('stop_signal_received') == 'TERM':
            external = not previous.get('usr1_before_term', False)
        if (ambiguous_term or external) and not (root / 'OWNER_CONTINUE').exists():
            return True
    return False


def campaign_evidence(root: Path, *, current_start: str = '', current_job: str = '',
                      current_name: str = '') -> tuple[dict[str, object], list[str]]:
    state_path = root / 'STATE.json'
    value: object = cast(object, json.loads(state_path.read_text())) if state_path.exists() or state_path.is_symlink() else {}
    if not isinstance(value, dict):
        # Operator reconciliation consumes this established ValueError refusal.
        raise ValueError('segment_state: STATE must be an object; preserve state for operator reconciliation')  # noqa: TRY004
    state = cast(dict[str, object], value)
    if state_path.exists() and state.get('status') not in (
            'RUNNING', 'PAUSED', 'REJECTED', 'FAILED', 'COMPLETE'):
        raise ValueError('segment_state: missing or invalid STATE status; preserve state for operator reconciliation')
    rejected: list[str] = []
    directory = root / 'receipts'
    paths = [p for p in directory.iterdir() if p.match('segment-*.json')] if directory.exists() or directory.is_symlink() else []
    paths += [p for p in root.iterdir() if p.match('.failure-reserve-*.json')] if root.exists() else []
    rows: list[tuple[bool, dict[str, object]]] = []
    acknowledged_failure_rows: set[int] = set()
    for path in paths:
        value = cast(object, json.loads(path.read_text()))
        if not isinstance(value, dict):
            # Receipt consumers retain the exact ValueError class and message.
            raise ValueError('segment_receipt: outcome record must be an object: ' + path.name)  # noqa: TRY004
        row = cast(dict[str, object], value)
        reserve = path.name.startswith('.failure-reserve-')
        physical = row.get('physical_sequence')
        if reserve and (type(physical) is not int or not 1 <= physical <= MAX_SEQUENCE):
            raise ValueError('segment_receipt: missing or invalid physical reservation in ' + path.name)
        field = 'selected_outcome' if reserve else 'disposition'
        allowed = ('U', 'P', 'R', 'F') if reserve else (
            'RUNNING', 'PAUSED', 'COMPLETE', 'FAILED', 'REJECTED', 'LOST',
            'KILLED_WALLTIME', 'KILLED_EXTERNAL', 'SKIPPED')
        if row.get(field) not in allowed:
            raise ValueError('segment_receipt: missing or invalid outcome evidence in ' + path.name
                             + '; preserve state for operator reconciliation')
        rows.append((reserve, row))
        if not reserve and row.get('disposition') == 'FAILED' and state.get('status') != 'FAILED':
            from offshore_dl.finalization_repair import load_finalization_repair

            repair = load_finalization_repair(root)
            if repair is not None and repair.acknowledges_failed_receipt(path, path.read_bytes()):
                acknowledged_failure_rows.add(id(row))
        if row[field] == ('R' if reserve else 'REJECTED') or (
                not reserve and row[field] in ('LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL')
                and row.get('exit_code') == 4):
            rejected.append(hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    execution_rows = [row for reserve, row in rows if not reserve]
    validate_invocation_generations(execution_rows)
    # The builtin startup marker precedes every subprocess. A child start or
    # batch end must explicitly name it; stale STATE/receipts cannot resolve it.
    skipped_rows: list[dict[str, object]] = []
    for path in directory.glob('skipped-*.json'):
        value = cast(object, json.loads(path.read_text()))
        if not isinstance(value, dict):
            # Skipped-receipt failures keep their established ValueError class.
            raise ValueError('unresolved_segment: skipped receipt must be an object')  # noqa: TRY004
        skipped = cast(dict[str, object], value)
        if skipped.get('disposition') != 'SKIPPED' or any(
                field in skipped for field in ('invocation_id', 'physical_sequence', 'execution_admitted')):
            raise ValueError('unresolved_segment: skipped receipt claims execution')
        for execution in execution_rows:
            if (skipped.get('segment_id') == execution.get('segment_id')
                    and (execution.get('execution_admitted') is True
                         or execution.get('disposition') in ('RUNNING', 'PAUSED', 'COMPLETE'))
                    and ('invocation_id' in execution)
                    and (not skipped.get('batch_start_id') or not execution.get('batch_start_id')
                         or skipped['batch_start_id'] == execution['batch_start_id'])):
                raise ValueError('unresolved_segment: skipped and execution receipts disagree')
        skipped_rows.append(skipped)
    audit_rows = execution_rows + skipped_rows
    for index, row in enumerate(audit_rows):
        for other in audit_rows[:index]:
            if (row.get('batch_start_id') and row.get('batch_start_id') == other.get('batch_start_id')
                    and any(field in row and field in other and row[field] != other[field]
                            for field in BINDING_FIELDS)):
                raise ValueError('unresolved_segment: batch start bindings disagree')
    for marker in root.glob('.batch-start-*'):
        if marker.name != current_start and not any(row.get('batch_start_id') == marker.name for row in audit_rows):
            raise ValueError('unresolved_segment: batch started without start/end evidence: ' + marker.name)
    # An afterany predecessor may die before Bash executes even its first
    # builtin. Its already-durable submission is not permission to omit it.
    # Issuance is invocation context, not a property of the surviving files.
    # Empty names are supported direct callers; an unrecognised nonempty name
    # must not excuse the submitter's grant and predecessor requirements.
    issued = re.fullmatch(r's1seg-(?:deeponet|patchtst|fkmad|mambasl|convtimenet|random_forest|lstm)-([1-9][0-9]*)-(.+)', current_name)
    if current_name and issued is None:
        raise ValueError('unresolved_segment: unrecognised_submission_name; launch through the '
                         + 'grant-validating submitter or obtain operator reconciliation')
    journal = root / 'submissions.jsonl'
    if issued is not None and not journal.exists():
        raise ValueError('unresolved_segment: missing_submission_journal; preserve the campaign '
                         + 'and restore the journal from authenticated records or obtain operator reconciliation')
    if journal.exists() or journal.is_symlink():
        submitted: list[tuple[int, str]] = []
        intents: list[tuple[int, str]] = []
        records: list[dict[str, object]] = []
        lines = journal.read_text().splitlines()
        if not lines:
            raise ValueError('unresolved_segment: empty_submission_journal; restore authenticated history')
        for line in lines:
            entry = cast(object, json.loads(line))
            if not isinstance(entry, dict):
                # Journal reconciliation preserves the existing ValueError refusal.
                raise ValueError('unresolved_segment: invalid submission journal row')  # noqa: TRY004
            record = cast(dict[str, object], entry)
            records.append(record)
            sequence = record.get('sequence')
            if type(sequence) is not int or not 1 <= sequence <= MAX_SEQUENCE:
                raise ValueError('unresolved_segment: invalid submission generation')
            if record.get('kind') == 'intent':
                nonce = record.get('nonce')
                if not isinstance(nonce, str) or not nonce:
                    raise ValueError('unresolved_segment: missing submission nonce')
                intents.append((sequence, nonce))
            elif record.get('kind') == 'submitted':
                job = record.get('job_id')
                if not isinstance(job, str) or not job:
                    raise ValueError('unresolved_segment: invalid submitted job')
                submitted.append((sequence, job))
            else:
                raise ValueError('unresolved_segment: missing or invalid submission kind')
        current = [sequence for sequence, job in submitted if issued is not None and job == current_job]
        # A batch can start before the submitter receives the job ID. Its
        # digest-covered job name names the intent fsynced BEFORE submission.
        if not current and issued is not None:
            current = [sequence for sequence, nonce in intents
                       if str(sequence) == issued[1] and nonce == issued[2]]
            if not current:
                raise ValueError('unresolved_segment: current batch has no matching submission intent')
        if len(current) > 1:
            raise ValueError('unresolved_segment: ambiguous submitted generation')
        if current and issued is not None and str(current[0]) != issued[1]:
            raise ValueError('unresolved_segment: submission name/sequence mismatch')
        for index, record in enumerate(records):
            if (issued is not None and record.get('job_id') == current_job
                    and 'nonce' in record and record['nonce'] != issued[2]):
                raise ValueError('unresolved_segment: submission name/nonce mismatch')
            for other in records[:index]:
                if ('campaign_id' in record and 'campaign_id' in other
                        and record['campaign_id'] != other['campaign_id']):
                    raise ValueError('unresolved_segment: submission campaigns disagree')
                same_nonce = ('nonce' in record and 'nonce' in other
                              and record['nonce'] == other['nonce'])
                same_job = ('job_id' in record and 'job_id' in other
                            and record['job_id'] == other['job_id'])
                if (same_nonce or same_job) and any(
                        field in record and field in other and record[field] != other[field]
                        for field in ('sequence', 'nonce', 'job_id')):
                    raise ValueError('unresolved_segment: submission bindings disagree')
        # The current generation itself proves that every lower allocation was
        # issued. A surviving subset of the journal cannot discharge that debt.
        last_predecessor = current[0] - 1 if current else max(
            sequence for sequence, _ in submitted + intents)
        predecessors = {sequence for sequence, _ in submitted if sequence <= last_predecessor}
        if len(predecessors) != last_predecessor:
            raise ValueError('unresolved_segment: incomplete predecessor submission history')
        # An owner restart can issue a new nonce at an old physical suffix.
        # Those earlier issues remain obligations even at the same/higher
        # sequence. The journal is append-only; future queued issues follow the
        # current intent. Lower generations remain required even after row loss.
        current_position = min((index for index, record in enumerate(records)
                                if current and record['sequence'] == current[0]
                                and (record.get('job_id') == current_job or (
                                    issued is not None and record.get('kind') == 'intent'
                                    and record.get('nonce') == issued[2]))), default=len(records))

        def predecessor(record: Mapping[str, object], position: int) -> bool:
            if not current or cast(int, record['sequence']) < current[0] or position < current_position:
                return True
            return record['sequence'] == current[0] and (
                record.get('job_id') != current_job if record['kind'] == 'submitted'
                else issued is not None and record.get('nonce') != issued[2])

        for index, record in enumerate(records):
            if record['kind'] == 'intent' and predecessor(record, index):
                # Legacy acknowledgements omit nonce. They can resolve only a
                # unique intent for that generation, never two distinct issues.
                unique_intent = len({nonce for seq, nonce in intents if seq == record['sequence']}) == 1
                if not any(done['kind'] == 'submitted' and done['sequence'] == record['sequence']
                           and (done.get('nonce') == record['nonce']
                                or ('nonce' not in done and unique_intent)) for done in records):
                    raise ValueError('unresolved_segment: predecessor submission is unresolved')
            if record['kind'] == 'submitted':
                job = record['job_id']
                if any(row.get('segment_id') == job and 'scheduler_job_id' in row
                       and row['scheduler_job_id'] != job for row in audit_rows):
                    raise ValueError('unresolved_segment: submitted job and receipt scheduler disagree')
                if predecessor(record, index) and not any(row.get('segment_id') == job for row in audit_rows):
                    raise ValueError('unresolved_segment: submitted predecessor has no execution evidence')
    for reserve, row in rows:
        if reserve and any(
                row['physical_sequence'] == execution.get('physical_sequence')
                and any(field in row and field in execution and row[field] != execution[field]
                        for field in BINDING_FIELDS)
                for execution in execution_rows):
            raise ValueError('unresolved_segment: reserve and receipt reservation bindings disagree')
        if (reserve and row['selected_outcome'] in ('P', 'U')
                and not any(binding_matches(row, execution) for execution in execution_rows)):
            raise ValueError('unresolved_segment: reserve has no completely bound execution receipt; '
                             'preserve records and obtain operator reconciliation')
        bound = [pending for is_reserve, pending in rows
                 if is_reserve and binding_matches(row, pending)]
        if (not reserve and any(pending.get('selected_outcome') == 'R' for pending in bound)
                and (row.get('execution_admitted') is True or row['disposition'] in ('PAUSED', 'COMPLETE'))):
            raise ValueError('unresolved_segment: rejection reserve contradicts admitted execution')
        if not reserve and row['disposition'] in ('LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL'):
            # Signals describe termination, never the outcome selected before it.
            # Restore can also turn RUNNING into LOST without observing a death.
            selected = any(pending.get('selected_outcome') in ('P', 'R') for pending in bound)
            token = row.get('terminal_token')
            death = row.get('exit_code') in (137, 139) and (
                any(pending.get('selected_outcome') == 'U' for pending in bound)
                and isinstance(token, str) and bool(token)
                and hashlib.sha256(token.encode()).hexdigest() == row.get('invocation_token_sha256'))
            # An unauthenticated pre-first-snapshot death can only reach the
            # fresh-root identity/refusal gate, never authenticate committed work.
            initial_death = (row.get('exit_code') in (137, 139) and not (root / 'LATEST').exists()
                             and 'checkpoint_before' in row and 'checkpoint_after' in row
                             and row['checkpoint_before'] is None and row['checkpoint_after'] is None)
            # Only the batch's explicit post-gates, pre-child selection certifies
            # this no-execution exit. The signal marker or exit code alone cannot.
            signal = row.get('prestart_signal')
            signals = row.get('batch_signals')
            prestart = (signal in ('USR1', 'TERM')
                        and row.get('disposition') == ('KILLED_WALLTIME' if signal == 'USR1' else 'KILLED_EXTERNAL')
                        and row.get('exit_code') == (138 if signal == 'USR1' else 143)
                        and isinstance(signals, list) and signal in signals
                        and 'invocation_id' not in row and 'execution_admitted' not in row
                        and 'checkpoint_before' in row and 'checkpoint_after' in row
                        and (row['checkpoint_before'] is None or type(row['checkpoint_before']) is int)
                        and type(row['checkpoint_before']) is type(row['checkpoint_after'])
                        and row['checkpoint_before'] == row['checkpoint_after'])
            if not (row.get('exit_code') == 4 or selected or death or initial_death or prestart):
                raise ValueError('unresolved_segment: missing terminal outcome or authenticated hard-death '
                                 + 'or prestart selection evidence; preserve all state, repair the cause, '
                                 + 'and obtain operator reconciliation before retrying')
        if (not reserve and row.get('end_observation') == 'batch'
                and row['disposition'] in ('PAUSED', 'REJECTED') and not bound):
            raise ValueError('unresolved_segment: batch-selected outcome has no complete binding')
        if (not reserve and row['disposition'] == 'FAILED' and state.get('status') != 'FAILED'
                and id(row) not in acknowledged_failure_rows
                and not any(is_reserve and pending.get('selected_outcome') == 'F'
                            for is_reserve, pending in rows)):
            raise ValueError('unresolved_segment: FAILED receipt has no persisted failure STATE or reserve; '
                             + 'preserve state for operator reconciliation; retry alone cannot recover it')
        # Admission can itself fail to persist. A bound invocation still owns
        # a reserve; the unbound initial-death/prestart exceptions cannot release it.
        unfinished = row.get('disposition') == 'RUNNING' or (
            'invocation_id' in row
            and row.get('disposition') in ('LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL'))
        if not reserve and unfinished and not bound:
            raise ValueError('unresolved_segment: unfinished invocation has no reserve; '
                             + 'preserve state for operator reconciliation')
    if (state.get('status') in ('RUNNING', 'PAUSED')
            and (root / 'LATEST').exists() and not rejected):
        _ = required_counter(state, 'segments_used', minimum=0)
    if (state.get('status') in ('RUNNING', 'PAUSED') and state.get('segments_used', 0) != 0
            and not rejected and not any(not reserve for reserve, _ in rows)):
        raise ValueError('unresolved_segment: used allocations have no receipt evidence; '
                         + 'preserve state for operator reconciliation')
    reconcile_retained_claims(root, state, execution_rows,
                              [row for reserve, row in rows if reserve])
    return state, sorted(set(rejected))


def pending_rejection(state: dict[str, object], rejected: list[str]) -> bool:
    restart = state.get('rejection_restart', {})
    if not isinstance(restart, dict):
        # Rejection acknowledgement consumers retain the ValueError contract.
        raise ValueError('segment_state: rejection acknowledgement must be an object')  # noqa: TRY004
    acknowledged = cast(dict[str, object], restart).get('rejection_evidence_sha256', [])
    if not isinstance(acknowledged, list):
        # Preserve the rejection-evidence ValueError class and diagnostic.
        raise ValueError('segment_state: rejection evidence acknowledgement must be a list')  # noqa: TRY004
    covered: set[str] = set()
    for value in cast(list[object], acknowledged):
        if not isinstance(value, str):
            # Invalid evidence digests retain their established ValueError refusal.
            raise ValueError('segment_state: invalid rejection evidence digest')  # noqa: TRY004
        covered.add(value)
    return bool(set(rejected) - covered)
