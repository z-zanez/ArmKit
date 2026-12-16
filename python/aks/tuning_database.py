"""Opt-in, transactional tuning policies; reports are data, never executable paths.

Use trusted databases on filesystems with working SQLite locks and durability.
Rollback journaling is used, not WAL. No database is consulted by default builds.
"""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from .target import Target
from .tuning_selection import ConfirmationPolicy
from .tuning_resources import PreflightPolicy
from .tuning_batch import NativeBatchPolicy, validate_batch_policy
from .tuning_workspace import workspace_policy, workspace_request
from .tuning_order import prepare_search_order, validate_search_order
from .tuning import (TuningConfig, _buffers, _check_context, _context, _json,
                     _input_keys, _restore_report, _validate_report, _validate_search, _timing, _parallel_entry, tune)


_FORMAT = 'aks-tuning-database'
_VERSION = 1
_OPTIONS = ('rounds', 'repetitions', 'warmups', 'max_candidates', 'workspace_limit', 'max_seconds')


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('expected a lowercase SHA256 identifier')
    return value


def _key(context, configs, rtol, atol, options, policy=None, preflight=None, objective='checked', batch_policy=None, storage=None,
         search_order=None, parallel_entry='native', state_policy=None):
    _parallel_entry(parallel_entry)
    options = dict(options)
    options['max_seconds'] = float(options['max_seconds'])
    request = {'format': _FORMAT, 'version': _VERSION,
        'timing': _timing(objective), 'context': context,
        'configurations': [c.to_dict() for c in configs],
        'rtol': float(rtol), 'atol': float(atol), 'search': options}
    if policy is not None: request['selection_policy'] = policy.to_dict()
    if preflight is not None: request['preflight_policy'] = preflight.to_dict()
    if batch_policy is not None: request['batch_policy'] = batch_policy.to_dict()
    if storage is not None: request['workspace_policy'] = workspace_request(storage)
    if search_order is not None: request['search_order'] = list(search_order)
    if parallel_entry != 'native': request['parallel_entry'] = parallel_entry
    if state_policy is not None: request['state_policy'] = state_policy
    return _digest(_json(request))


def _report_key(report):
    if report.get('format') == 'aks-logical-grid-tuning':
        from .logical_grid_report import report_key
        return report_key(report)
    if report.get('format') == 'aks-grid-tuning':
        from .grid_tuning_report import report_key
        return report_key(report)
    _validate_report(report)
    configs = tuple(TuningConfig.from_dict(row['configuration']) for row in report['candidates'])
    options = {name: report['rounds_requested' if name == 'rounds' else name] for name in _OPTIONS}
    _validate_search(configs, rtol=report['rtol'], atol=report['atol'],
                     environment=report['context']['environment'], **options)
    policy = ConfirmationPolicy(**report['selection_policy']) if 'selection_policy' in report else None
    preflight = PreflightPolicy(**report['preflight_policy']) if 'preflight_policy' in report else None
    objective = 'native' if report['schema'] == 4 else 'checked'
    batch_policy = NativeBatchPolicy(**report['batch_policy']) if 'batch_policy' in report else None
    return _key(report['context'], configs, report['rtol'], report['atol'], options, policy, preflight, objective, batch_policy,
                report.get('workspace_policy'), report.get('search_order'), report.get('parallel_entry', 'native'),
                report.get('state_policy'))


@dataclass(frozen=True)
class TuningRecord:
    key: str
    digest: str
    _text: str

    @property
    def report(self):
        return json.loads(self._text)


def _record(key, digest, text):
    _identifier(key)
    _identifier(digest)
    if _digest(text) != digest:
        raise ValueError('tuning database report checksum mismatch')
    report = json.loads(text)
    if _report_key(report) != key:
        raise ValueError('tuning database policy key mismatch')
    return TuningRecord(key, digest, text)


class TuningConflictError(RuntimeError):
    """The active report changed since the caller inspected the policy."""


class TuningDatabase:
    """Immutable measurement history with a first-published active policy.

    Connections are operation-local. Transactions never encompass compilation,
    tuning or native calls. Concurrent misses may search twice; both reports are
    kept and the first committed policy wins, not the smallest cross-run timing.
    """

    _format = _FORMAT
    _version = _VERSION
    _report_key = staticmethod(_report_key)
    _record = staticmethod(_record)

    def __init__(self, path, *, timeout=10):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('database timeout must be finite and positive')
        self.path = Path(path).absolute()
        if self.path.is_symlink():
            raise ValueError('linked tuning database is unsupported')
        self.timeout = timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(create=True) as connection:
            connection.execute('BEGIN IMMEDIATE')
            objects = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view', 'trigger')")}
            if not objects:
                connection.execute('CREATE TABLE metadata (id INTEGER PRIMARY KEY CHECK(id=1), format TEXT NOT NULL, version INTEGER NOT NULL)')
                connection.execute('INSERT INTO metadata VALUES (1, ?, ?)', (self._format, self._version))
                connection.execute('CREATE TABLE reports (digest TEXT PRIMARY KEY, policy_key TEXT NOT NULL, report TEXT NOT NULL)')
                connection.execute('CREATE INDEX reports_by_policy ON reports(policy_key)')
                connection.execute('CREATE TABLE policies (policy_key TEXT PRIMARY KEY, digest TEXT NOT NULL REFERENCES reports(digest))')
            elif objects != {'metadata', 'reports', 'policies'}:
                raise ValueError('not an AKS tuning database')
            self._schema(connection)
            connection.commit()

    @contextmanager
    def _connection(self, *, create=False):
        if self.path.is_symlink():
            raise ValueError('linked tuning database is unsupported')
        mode = 'rwc' if create else 'rw'
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=' + mode,
                                     uri=True, timeout=self.timeout, isolation_level=None)) as connection:
            connection.execute('PRAGMA foreign_keys=ON')
            # Do not silently change an existing database's journaling mode.
            if connection.execute('PRAGMA journal_mode').fetchone()[0] != 'delete':
                raise ValueError('tuning database requires DELETE journal mode')
            connection.execute('PRAGMA synchronous=FULL')
            try:
                if not create: self._schema(connection)
                yield connection
            except BaseException:
                if connection.in_transaction: connection.rollback()
                raise

    @classmethod
    def _schema(cls, connection):
        if connection.execute('SELECT format, version FROM metadata WHERE id=1').fetchall() != [(cls._format, cls._version)]:
            raise ValueError('unsupported tuning database format/version')

    @classmethod
    def _lookup(cls, connection, key):
        row = connection.execute('SELECT p.digest, r.policy_key, r.report FROM policies p '
            'LEFT JOIN reports r ON r.digest=p.digest WHERE p.policy_key=?', (key,)).fetchone()
        if row is None: return None
        if row[1] != key or row[2] is None:
            raise ValueError('dangling or mismatched tuning database policy')
        return cls._record(key, row[0], row[2])

    def lookup(self, key):
        """Return a verified immutable record, or None for an exact-key miss."""
        _identifier(key)
        with self._connection() as connection:
            return self._lookup(connection, key)

    def publish(self, report):
        """Retain a valid report and return the first-committed active record."""
        text = _json(report)
        report = json.loads(text)
        key, digest = self._report_key(report), _digest(text)
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            previous = connection.execute('SELECT policy_key, report FROM reports WHERE digest=?', (digest,)).fetchone()
            if previous is not None and previous != (key, text):
                raise ValueError('conflicting tuning database report bytes')
            connection.execute('INSERT OR IGNORE INTO reports VALUES (?, ?, ?)', (digest, key, text))
            connection.execute('INSERT OR IGNORE INTO policies VALUES (?, ?)', (key, digest))
            selected = self._lookup(connection, key)
            connection.commit()
        return selected

    def history(self, key):
        """Inspect every retained report for a key; digest order is not ranking."""
        _identifier(key)
        with self._connection() as connection:
            rows = connection.execute('SELECT digest, report FROM reports WHERE policy_key=? ORDER BY digest', (key,)).fetchall()
        return tuple(self._record(key, digest, text) for digest, text in rows)

    def invalidate(self, key, *, expected_digest):
        """Remove only the inspected active pointer; retain measurement history."""
        _identifier(key)
        _identifier(expected_digest)
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            current = self._lookup(connection, key)
            if current is None:
                connection.commit()
                return False
            if current.digest != expected_digest:
                raise TuningConflictError('active tuning report changed; inspect it before invalidation')
            connection.execute('DELETE FROM policies WHERE policy_key=? AND digest=?', (key, expected_digest))
            connection.commit()
        return True


def tune_cached(kernel, inputs, configurations, *, database, compiler, reference,
                rtol, atol, environment, outputs=None, pool=None, target=None,
                rounds=8, repetitions=4, warmups=2, max_candidates=32,
                workspace_limit=1 << 30, max_seconds=300, policy=None, preflight=None, objective='checked', batch_policy=None,
                workspace=None, key_inputs=(), search_order=None, parallel_entry='native',
                input_reference=None, snapshot_limit=1 << 30, _entry=None):
    """Explicit lookup/search/restore at preparation time, never per native call.

    Exact misses search and publish; corruption, invalid arguments and failed
    correctness checks raise, rather than becoming cache misses. No lock is held
    while running native code. A concurrently published selection is revalidated.
    """
    if not isinstance(database, TuningDatabase) or database._format != _FORMAT:
        raise TypeError('an explicit TuningDatabase is required')
    _timing(objective)
    _parallel_entry(parallel_entry)
    options = dict(rounds=rounds, repetitions=repetitions, warmups=warmups,
        max_candidates=max_candidates, workspace_limit=workspace_limit, max_seconds=max_seconds)
    configs = _validate_search(configurations, rtol=rtol, atol=atol, environment=environment, **options)
    if search_order is not None:
        search_order = tuple(validate_search_order(search_order, len(configs)))
    validate_batch_policy(batch_policy, objective, repetitions)
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs), len(configs) if search_order is not None else max_candidates)
    prepare_search_order(search_order, len(configs), max_candidates,
                         policy.reference_index if policy is not None else None)
    if preflight is not None and not isinstance(preflight, PreflightPolicy):
        raise TypeError('expected PreflightPolicy')
    from .tuning_state import mutable_state, buffers, references, extend_context, reference_options
    state = mutable_state(kernel, inputs, outputs, reference, repetitions=repetitions,
                          input_reference=input_reference, snapshot_limit=snapshot_limit,
                          batch_policy=batch_policy, key_inputs=key_inputs)
    kernel, inputs, outputs, refs = (_buffers(kernel, inputs, outputs, reference) if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    storage = workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace_limit,
                               compiler=compiler, entry=_entry)
    target = target or Target.host()
    for config in configs:
        if config.schedule.threads > 1 and (pool is None or len(pool.cpus) < config.schedule.threads):
            raise ValueError('parallel candidates require a sufficient explicit pool')
    _input_keys(inputs, key_inputs)
    context = _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs)
    extend_context(context, state)
    _check_context(context)
    key = _key(context, configs, rtol, atol, options, policy, preflight, objective, batch_policy, storage,
               search_order, parallel_entry, None if state is None else state.report)
    record = database.lookup(key)
    common = dict(compiler=compiler, reference=refs, rtol=rtol, atol=atol,
        environment=environment, outputs=outputs, pool=pool, target=target, objective=objective, batch_policy=batch_policy,
        workspace=workspace, key_inputs=key_inputs)
    if _entry is not None: common['_entry'] = _entry
    if state is not None:
        common.update(reference_options(state))
        # Lookup performs no writes; release its snapshots before search/restore.
        state = None
    if parallel_entry != 'native':
        common['parallel_entry'] = parallel_entry
    if record is None:
        result = tune(kernel, inputs, configs, policy=policy, preflight=preflight,
                      **({'search_order': search_order} if search_order is not None else {}), **common, **options)
        if _report_key(result.report) != key:
            raise RuntimeError('tuning context changed before publication')
        record = database.publish(result.report)
        if record.digest == _digest(_json(result.report)):
            result.cache_key, result.cache_digest = key, record.digest
            return result
    result = _restore_report(record.report, kernel, inputs, configs,
                             workspace_limit=workspace_limit, **common)
    result.cache_key, result.cache_digest = key, record.digest
    return result
