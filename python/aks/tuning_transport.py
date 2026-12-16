"""Bounded, non-pickle snapshots retaining tensor aliases and signed strides."""
from pathlib import Path

import numpy as np

from .program_bundle import _buffer_layout, _dtype, _view_extent
from .runtime import file_hash


def snapshot(tree, directory, limit):
    if type(limit) is not int or limit < 0:
        raise ValueError('snapshot_limit must be a nonnegative integer')
    arrays, ids = [], {}

    def encode(value):
        if value is None: return ['none']
        if type(value) is np.ndarray:
            if id(value) not in ids:
                if not value.flags.aligned:
                    raise ValueError('isolated tuning requires aligned tensor views')
                ids[id(value)] = len(arrays)
                arrays.append(value)
            return ['array', ids[id(value)]]
        if type(value) in (tuple, list):
            return [type(value).__name__, [encode(v) for v in value]]
        if type(value) is dict:
            if any(type(k) not in (str, int) for k in value):
                raise TypeError('snapshot mappings require string or integer keys')
            return ['dict', [[k, encode(v)] for k, v in value.items()]]
        raise TypeError('isolated tuning data requires plain NumPy tensors and containers')

    structure = encode(tree)
    signatures = [(a.ctypes.data, a.shape, a.strides, a.dtype, a.flags.writeable) for a in arrays]
    views, groups = _buffer_layout(arrays)
    size = sum(high-low for low, high, _ in groups)
    if size > limit:
        raise ValueError('isolated tensor spans exceed snapshot_limit')
    directory = Path(directory)
    directory.mkdir()
    storages = []
    for slot, (low, high, indices) in enumerate(groups):
        backing = np.zeros(high-low, dtype='u1')
        for index in indices:
            view, array = views[index], arrays[index]
            copied = np.ndarray(array.shape, dtype=array.dtype, buffer=backing,
                                offset=view['offset'], strides=array.strides)
            np.copyto(copied, array, casting='no')
        path = directory/f'{slot}.npy'
        np.save(path, backing, allow_pickle=False)
        storages.append(dict(bytes=high-low, alignment=low % 64, sha256=file_hash(path)))
    if signatures != [(a.ctypes.data, a.shape, a.strides, a.dtype, a.flags.writeable) for a in arrays]:
        raise ValueError('tensor metadata changed during isolated snapshot')
    return dict(version=1, tree=structure, views=views, storages=storages, bytes=size)


def restore(record, directory, limit):
    if (record.get('version') != 1 or type(limit) is not int or limit < 0
            or type(record.get('bytes')) is not int or not 0 <= record['bytes'] <= limit):
        raise ValueError('invalid isolated snapshot size/version')
    storages = record['storages']
    if any(type(s['bytes']) is not int or s['bytes'] < 0 or type(s['alignment']) is not int
           or not 0 <= s['alignment'] < 64 for s in storages):
        raise ValueError('invalid isolated storage description')
    if sum(s['bytes'] for s in storages) != record['bytes']:
        raise ValueError('isolated storage total mismatch')
    buffers = []
    for index, storage in enumerate(storages):
        path = Path(directory)/f'{index}.npy'
        if path.is_symlink() or file_hash(path) != storage['sha256']:
            raise ValueError('isolated storage checksum mismatch')
        saved = np.load(path, mmap_mode='r', allow_pickle=False)
        if saved.dtype != np.dtype('u1') or saved.shape != (storage['bytes'],):
            raise ValueError('isolated storage file shape/type mismatch')
        raw = np.empty(storage['bytes']+63, dtype='u1')
        offset = (storage['alignment']-raw.ctypes.data) % 64
        backing = raw[offset:offset+storage['bytes']]
        np.copyto(backing, saved)
        buffers.append(backing)
    arrays = []
    for view in record['views']:
        slot = view['storage']
        if type(slot) is not int or not 0 <= slot < len(buffers):
            raise ValueError('invalid isolated storage index')
        if (type(view['offset']) is not int or view['offset'] < 0
                or type(view['writeable']) is not bool
                or len(view['shape']) != len(view['strides'])
                or any(type(n) is not int or n < 0 for n in view['shape'])
                or any(type(n) is not int for n in view['strides'])):
            raise ValueError('invalid isolated tensor view')
        low, high = _view_extent(view)
        if low < 0 or high > len(buffers[slot]):
            raise ValueError('isolated tensor exceeds storage')
        array = np.ndarray(tuple(view['shape']), dtype=_dtype(view['dtype']), buffer=buffers[slot],
                           offset=view['offset'], strides=tuple(view['strides']))
        if not array.flags.aligned: raise ValueError('unaligned isolated tensor')
        array.flags.writeable = view['writeable']
        arrays.append(array)

    def decode(item):
        if item == ['none']: return None
        tag, value = item
        if tag == 'array':
            if type(value) is not int or not 0 <= value < len(arrays):
                raise ValueError('invalid isolated tensor index')
            return arrays[value]
        if tag in ('tuple', 'list'):
            values = [decode(v) for v in value]
            return tuple(values) if tag == 'tuple' else values
        if tag == 'dict':
            if any(type(k) not in (str, int) for k, _ in value) or len({k for k,_ in value}) != len(value):
                raise ValueError('invalid isolated mapping')
            return {k: decode(v) for k,v in value}
        raise ValueError('invalid isolated snapshot tree')

    return decode(record['tree'])
