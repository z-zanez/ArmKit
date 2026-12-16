"""Scheduled two-host exclusion and owner-death check on the actual cache FS."""
import argparse
import json
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

from aks.runtime import cache_lock


def await_file(path):
    deadline = time.monotonic() + 240
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(str(path))
        time.sleep(.1)
    return json.loads(path.read_text())


def publish(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=('holder', 'waiter'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    key = args.root / 'artifact'
    if args.role == 'holder':
        code = '''from pathlib import Path
import sys, time
from aks.runtime import cache_lock
with cache_lock(Path(sys.argv[1])):
    print('LOCKED', flush=True)
    time.sleep(300)
'''
        child = subprocess.Popen([sys.executable, '-B', '-c', code, str(key)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            ready, _, _ = select.select([child.stdout], [], [], 30)
            assert ready and child.stdout.readline().strip() == 'LOCKED'
            publish(args.root / 'ready.json', dict(host=host, pid=child.pid))
            observed = await_file(args.root / 'contended.json')
            assert observed['host'] != host, 'cross-host test ran on one host'
            assert child.poll() is None, 'holder died before exclusion was observed'
            child.kill()
            child.wait(timeout=10)
            report = dict(host=host, peer=observed['host'], returncode=child.returncode)
            publish(args.root / 'holder.json', report)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)
    else:
        held = await_file(args.root / 'ready.json')
        assert held['host'] != host, 'cross-host test ran on one host'
        try:
            with cache_lock(key, timeout=.2):
                raise AssertionError('cross-host live lock was not exclusive')
        except TimeoutError:
            publish(args.root / 'contended.json', dict(host=host))
        with cache_lock(key, timeout=30):
            report = dict(host=host, peer=held['host'], acquired_after_death=True)
        finished = await_file(args.root / 'holder.json')
        assert finished['returncode'] < 0
        publish(args.root / 'waiter.json', report)
    print('CROSS_HOST_LOCK_PASS', args.role, json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
