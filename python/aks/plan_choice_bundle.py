"""Internal immutable choice bundles, loaded without numerical compilation.

Native files must come from a trusted source; hashes detect corruption, not
malicious code. Callers supply one root pool and keep exports immutable.
"""
import json
import os
from pathlib import Path
import shutil
import tempfile
from contextlib import nullcontext

from .bundle import OperatorBundle, _json, export_bundle
from .plan_choice import ChoiceExecutable, _integer, _plan_contract
from .alias_choice import AliasChoice, parse_selector, selector_headers
from .runtime import file_hash


def _schedule(bundle):
    from .schedule import Schedule
    data = bundle.manifest
    if data['kind'] == 'parallel': return bundle.schedule
    return Schedule(**data['libraries'][data['children'][0]]['artifact']['metadata']['schedule'])


class ChoiceBundle:
    _path = OperatorBundle._path

    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        if self.directory.is_symlink(): raise ValueError('choice root cannot be a symlink')
        self._manifest = _json(self._path('choice.json'))
        self._validate()

    @property
    def manifest(self): return json.loads(json.dumps(self._manifest))

    def _validate(self):
        data = self._manifest
        keys = {'format', 'version', 'selector', 'branches', 'workspace_bytes', 'workers', 'files'}
        if (type(data) is not dict or set(data) != keys or data['format'] != 'aks-plan-choice'
                or type(data['version']) is not int or data['version'] != 1):
            raise ValueError('invalid choice bundle format')
        selector = parse_selector(data['selector'])
        names = ['plans/' + str(i) for i in range(selector.fallback + 1)]
        if data['branches'] != names:
            raise ValueError('choice branch paths or fallback differ')
        files = data['files']
        if type(files) is not dict or not files:
            raise ValueError('missing choice file hashes')
        for name, digest in files.items():
            if (type(digest) is not str or len(digest) != 64 or
                    any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('invalid choice file digest')
            if file_hash(self._path(name)) != digest:
                raise ValueError('choice hash mismatch: ' + name)
        expected = {'include/aks/' + name for name in selector_headers(selector)} | {'selector.c'}
        branches = []
        for name in names:
            manifest = name + '/manifest.json'
            if manifest not in files: raise ValueError('branch manifest is not hashed')
            branch = OperatorBundle(self._path(manifest).parent)
            expected.add(manifest)
            for path, digest in branch.manifest['files'].items():
                full = name + '/' + path
                if files.get(full) != digest:
                    raise ValueError('choice and branch file digests differ')
                expected.add(full)
            branches.append(branch)
        if set(files) != expected: raise ValueError('choice file index differs')
        for name in selector_headers(selector):
            header = Path(__file__).parent / 'native' / name
            if file_hash(header) != files['include/aks/' + name]:
                raise ValueError('choice selector header differs from installed runtime')
        if self._path('selector.c').read_text() != selector.emit_c('aks_exported_choice'):
            raise ValueError('native selector differs from choice metadata')
        base = branches[-1]
        ranks = tuple(len(n.shape) for n in base.kernel.inputs)
        if selector.input_ranks != ranks: raise ValueError('choice input ranks differ')
        if type(selector) is AliasChoice: selector.validate_kernel(base.kernel)
        elif selector.output_ranks and selector.output_ranks != tuple(len(n.shape) for n in base.kernel.outputs):
            raise ValueError('choice output ranks differ')
        contract = _plan_contract(base.kernel, _schedule(base))
        baseline = base.manifest
        for branch in branches:
            manifest = branch.manifest
            if _plan_contract(branch.kernel, _schedule(branch)) != contract:
                raise ValueError('choice branch contracts differ')
            if (manifest['kind'] != baseline['kind'] or manifest['platform'] != baseline['platform']
                    or manifest.get('pool') != baseline.get('pool')):
                raise ValueError('choice branch platforms or pool ABIs differ')
            if ('pool' in manifest and
                    manifest['files'][manifest['pool']['library']] != baseline['files'][baseline['pool']['library']]):
                raise ValueError('choice branches require different pool runtimes')
        size = _integer(data['workspace_bytes'], 0, (1 << 63) - 1, 'choice workspace')
        workers = _integer(data['workers'], 0, (1 << 31) - 1, 'choice workers')
        if size != max(b.manifest['workspace_bytes'] for b in branches):
            raise ValueError('choice workspace budget differs')
        expected_workers = max(b.schedule.threads for b in branches) if baseline['kind'] == 'parallel' else 0
        if workers != expected_workers:
            raise ValueError('choice worker budget differs')
        self.selector, self.branches = selector, tuple(branches)
        self.workspace_bytes, self.workers = size, workers

    @property
    def kernel(self): return self.branches[-1].kernel

    @property
    def schedule(self): return _schedule(self.branches[-1])

    def _refresh(self):
        if _json(self._path('choice.json')) != self._manifest:
            raise ValueError('choice manifest changed after inspection')
        self._validate()

    def create_pool(self, *, cpus=None, placement='first', numa_nodes=None, native_support=None):
        self._refresh()
        if not self.workers: raise ValueError('serial choice does not use a pool')
        # Validate every branch before allocating workers or loading a library.
        for branch in self.branches: branch._compatible()
        owner = max(self.branches, key=lambda branch: branch.schedule.threads)
        return owner.create_pool(cpus=cpus, placement=placement, numa_nodes=numa_nodes,
                                 native_support=native_support)

    def load(self, *, pool=None, max_workspace_bytes=1 << 30):
        from .pool import NativePool
        _integer(max_workspace_bytes, 0, (1 << 63) - 1, 'workspace budget')
        self._refresh()
        if self.workspace_bytes > max_workspace_bytes:
            raise ValueError('choice exceeds workspace budget')
        if self.workers and (not isinstance(pool, NativePool) or len(pool.cpus) < self.workers):
            raise ValueError('choice requires a sufficient explicit root pool')
        if not self.workers and pool is not None: raise ValueError('serial choice does not use a pool')
        with pool._borrow() if pool is not None else nullcontext():
            # Check every branch before loading any numerical library.
            for branch in self.branches: branch._compatible(pool.target if pool is not None else None)
            return ChoiceExecutable(self.selector, tuple(b.load(pool=pool) for b in self.branches))


def export_choice(executable, destination):
    from .choice_artifact import ChoiceArtifact
    if type(executable) not in (ChoiceExecutable, ChoiceArtifact):
        raise TypeError('export requires a checked execution choice')
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with executable.pool._borrow() if executable.pool is not None else nullcontext():
        with tempfile.TemporaryDirectory(prefix='.aks-choice-', dir=destination.parent) as temporary:
            root = Path(temporary) / 'choice'
            root.mkdir()
            names, files = [], {}
            for index, branch in enumerate(executable.branches):
                name = 'plans/' + str(index)
                export_bundle(branch, root / name)
                names.append(name)
                data = OperatorBundle(root / name).manifest
                files.update((name + '/' + path, digest) for path, digest in data['files'].items())
                files[name + '/manifest.json'] = file_hash(root / name / 'manifest.json')
            header = root / 'include/aks/plan_choice.h'
            header.parent.mkdir(parents=True)
            for name in selector_headers(executable.selector):
                shutil.copyfile(Path(__file__).parent / 'native' / name, header.parent / name)
            (root / 'selector.c').write_text(executable.selector.emit_c('aks_exported_choice'),
                                           encoding='utf-8', newline='\n')
            for name in (*('include/aks/' + n for n in selector_headers(executable.selector)), 'selector.c'):
                files[name] = file_hash(root / name)
            data = dict(format='aks-plan-choice', version=1, selector=executable.selector.to_dict(),
                        branches=names, workspace_bytes=executable.workspace_bytes,
                        workers=max(b.schedule.threads for b in executable.branches) if executable.pool is not None else 0,
                        files=files)
            (root / 'choice.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n',
                                            encoding='utf-8', newline='\n')
            ChoiceBundle(root)
            if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
            os.rename(root, destination)
    return destination
