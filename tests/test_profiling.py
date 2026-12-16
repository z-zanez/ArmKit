from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from aks.__main__ import main
from aks.profiling import parse_perf_stat, profile_command


class PerfParserTests(unittest.TestCase):
    def test_precision_scaling_and_optional_metrics(self):
        rows = parse_perf_stat('# perf stat\n9007199254740993;;cycles:u;3000;50.00;;\n'
                               '2.5;;instructions:u;6000;100.00;0.4;insn per cycle\n'
                               '<not counted>;;cache-misses:u;0;0.00;;\n')
        self.assertEqual(rows[0]['value'], 9007199254740993)
        self.assertEqual(rows[0]['running_percent'], 50)
        self.assertTrue(rows[0]['multiplexed'])
        self.assertEqual(rows[1]['value'], 2.5)
        self.assertFalse(rows[1]['multiplexed'])
        self.assertIsNone(rows[2]['value'])
        self.assertEqual(rows[2]['status'], 'not-counted')
        self.assertEqual(json.loads(json.dumps(rows)), rows)

    def test_missing_unsupported_zero_and_older_fields(self):
        rows = parse_perf_stat('0;;cycles:u\n<not supported>;;instructions:u;0;100.00\n')
        self.assertEqual(rows[0]['value'], 0)
        self.assertIsNone(rows[0]['running_percent'])
        self.assertEqual(rows[1]['status'], 'not-supported')
        self.assertEqual(rows[2]['status'], 'missing')
        self.assertIsNone(rows[2]['value'])

    def test_perf_implicit_userspace_domain_is_preserved_not_assumed(self):
        row, = parse_perf_stat('3.68;msec;task-clock:u;3678030;100.00;0.502;CPUs utilized\n', ('task-clock',))
        self.assertEqual(row['event'], 'task-clock')
        self.assertEqual(row['reported_event'], 'task-clock:u')
        self.assertTrue(row['scope_adjusted'])
        self.assertEqual(row['value'], 3.68)
        for requested in (('task-clock:k',), ('cycles',)):
            with self.assertRaises(ValueError):
                parse_perf_stat('1;msec;task-clock:u;1;100\n', requested)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            parse_perf_stat('1;;cycles:u\n2;;cycles:u\n', ('cycles', 'cycles:u'))

    def test_rejects_unexpected_duplicate_and_invalid_counts(self):
        for data in ('NaN;;cycles:u', 'inf;;cycles:u', '-1;;cycles:u', '1;;cycles:u;1;101',
                     '1;;cycles:u;1;0', '1;;bogus', '1;;cycles:u\n1;;cycles:u', 'bad row',
                     'CPU0;1;;cycles:u;1;100', '1.0;5;;cycles:u;1;100'):
            with self.subTest(data=data), self.assertRaises(ValueError): parse_perf_stat(data)
        with self.assertRaises(TypeError): parse_perf_stat('', 'cycles')
        with self.assertRaises(ValueError): parse_perf_stat('', ('cycles', 'cycles'))


class PerfCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Older platform implementations launch helper commands. Keep those
        # outside the mocked perf subprocess protocol tested below.
        for name, value in (('platform', 'test-platform'), ('machine', 'test-machine')):
            mock = patch('aks.profiling.platform.' + name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_unavailable_never_executes_and_refuses_overwrite(self):
        with patch('aks.profiling.platform.system', return_value='Windows'), patch('subprocess.Popen') as popen:
            report = profile_command(['no-program'], self.root / 'result')
        popen.assert_not_called()
        self.assertEqual(report['status'], 'unavailable')
        self.assertFalse(report['perf_launched'])
        with self.assertRaises(FileExistsError): profile_command(['no-program'], self.root / 'result')

    def test_argument_rejections_before_output(self):
        for command, events, timeout in [('shell text', ('cycles',), 5), ([], ('cycles',), 5),
                                        (['true'], ('--output=x',), 5), (['true'], ('cycles',), float('nan'))]:
            with self.subTest(command=command, events=events, timeout=timeout), self.assertRaises((ValueError, TypeError)):
                profile_command(command, self.root / 'invalid', events=events, timeout=timeout)
        self.assertFalse((self.root / 'invalid').exists())

    def test_wrapper_preserves_argv_logs_and_failed_command(self):
        def launch(args, **kwargs):
            self.assertFalse(kwargs.get('shell', False))
            self.assertTrue(kwargs['start_new_session'])
            self.assertEqual(kwargs['env']['LC_ALL'], 'C')
            self.assertEqual(args[-4:], ['--', 'program', 'a b', '$(no shell)'])
            Path(args[args.index('-o') + 1]).write_text('100;;cycles:u;90;100.00\n')
            kwargs['stdout'].write(b'program result\n')
            kwargs['stderr'].write(b'program failed\n')
            process = unittest.mock.Mock(returncode=7)
            return process
        with patch('aks.profiling.platform.system', return_value='Linux'), \
                patch('aks.profiling.shutil.which', return_value='/usr/bin/perf'), \
                patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'perf version test', b'')), \
                patch('subprocess.Popen', side_effect=launch) as popen:
            result = profile_command(['program', 'a b', '$(no shell)'], self.root / 'failed', events=('cycles:u',))
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['perf_returncode'], 7)
        self.assertEqual(result['counters'][0]['value'], 100)
        self.assertEqual(set(result['artifacts']), {'perf.csv', 'stdout.log', 'stderr.log'})
        self.assertEqual(json.loads((self.root/'failed/report.json').read_text()), result)

    def test_cli_status_and_argument_boundary(self):
        with patch('aks.profiling.profile_command', return_value={'status': 'incomplete'}) as run, redirect_stdout(io.StringIO()):
            status = main(['profile', '--output', str(self.root/'cli'), '--event', 'cycles', '--', 'app', '--x'])
        self.assertEqual(status, 2)
        self.assertEqual(run.call_args.args[0], ['app', '--x'])
        self.assertEqual(run.call_args.kwargs['events'], ['cycles'])

    def test_success_incomplete_and_invalid_output_are_distinct(self):
        for name, raw, expected in (('valid', '0;;cycles;1;100\n', 'complete'),
                                     ('missing', '', 'incomplete'),
                                     ('unsupported', '<not supported>;;cycles;0;0\n', 'incomplete'),
                                     ('malformed', 'this is not CSV', 'failed')):
            def launch(args, **kwargs):
                Path(args[args.index('-o') + 1]).write_text(raw)
                return unittest.mock.Mock(returncode=0)
            with self.subTest(name=name), patch('aks.profiling.platform.system', return_value='Linux'), \
                    patch('aks.profiling.shutil.which', return_value='/usr/bin/perf'), \
                    patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'perf test', b'')), \
                    patch('subprocess.Popen', side_effect=launch):
                report = profile_command(['true'], self.root / name, events=('cycles',))
                self.assertEqual(report['status'], expected)
                self.assertEqual(report['error'] is not None, name == 'malformed')

    def test_timeout_kills_only_created_process_group_and_retains_report(self):
        process = unittest.mock.Mock(returncode=-9, pid=12345)
        process.wait.side_effect = [subprocess.TimeoutExpired('perf', 1), -9]
        process.poll.return_value = -9
        with patch('aks.profiling.platform.system', return_value='Linux'), \
                patch('aks.profiling.shutil.which', return_value='/usr/bin/perf'), \
                patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'perf test', b'')), \
                patch('subprocess.Popen', return_value=process), \
                patch('aks.profiling.signal.SIGKILL', 9, create=True), \
                patch('aks.profiling.os.killpg', create=True) as kill:
            report = profile_command(['sleep', '30'], self.root/'timeout', timeout=1)
        kill.assert_called_once_with(12345, 9)
        self.assertEqual(report['status'], 'timed-out')
        self.assertTrue(report['timed_out'])
        self.assertEqual(report['perf_returncode'], -9)


@unittest.skipUnless(os.environ.get('AKS_PERF_TESTS') == '1', 'requires scheduled Linux perf validation')
class NativePerfTests(unittest.TestCase):
    def test_real_perf_reports_counted_or_unavailable_without_fallback(self):
        output = Path(os.environ['AKS_PERF_OUTPUT'])
        report = profile_command(['/bin/true'], output, events=('task-clock',), timeout=10)
        self.assertIn(report['status'], ('complete', 'incomplete', 'unavailable', 'failed'))
        if report['status'] == 'complete':
            self.assertEqual(report['counters'][0]['event'], 'task-clock')
            self.assertEqual(report['counters'][0]['status'], 'counted')
        else:
            if report['status'] == 'failed':
                self.assertIsNone(report['error'], 'adapter failure must not masquerade as denied counter access')
                self.assertNotEqual(report['perf_returncode'], 0)
            self.assertTrue(report['error'] or (output / 'stderr.log').read_text() or report['counters'])


if __name__ == '__main__': unittest.main()
