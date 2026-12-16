"""Roles of lowered Arm operations, not instruction counts or cycle costs.

ZA-to-vector reads move register data. ZA-to-workspace exports also access
memory. Keep those roles distinct from SVE work and outer-product updates.
"""

MATRIX_OPS = frozenset(('arm_mopa','arm_mopa_i8','arm_mopa_f16',
                        'arm_mopa_bf16','arm_f64_mopa'))
ZA_READS = frozenset(('arm_za_read','arm_za_read_i32','arm_za_read_vertical_f32',
                      'arm_za_read_vertical_i32','arm_f64_za_read'))
ZA_STORES = frozenset(('arm_za_workspace_store_horizontal','arm_za_workspace_store_vertical',
                       'arm_f64_za_store_output','arm_f64_za_pack_store'))


def za_export(name):
    return name in ZA_READS or name in ZA_STORES


def memory_operation(name):
    if name in ZA_READS or name=='atomic_fence':
        return False
    # Match operation words, not accidental substrings such as "thread".
    words=name.split('_')
    return (any(word in ('load','store','read','write','gather','scatter','prefetch')
                or ((word.startswith('load') or word.startswith('store'))
                    and word[len('load') if word.startswith('load') else len('store'):][:1].isdigit())
                for word in words)
        or name in ('arm_source_halfs','arm_f64_za_restore_output') or name.startswith('atomic_'))


def vector_operation(name):
    return (name.startswith('arm_') and name not in MATRIX_OPS
        and not name.startswith(('arm_za_','arm_f64_za_')) and not memory_operation(name)
        and not any(word in name for word in ('predicate','stream'))
        and name not in ('arm_tile','arm_f64_all_true'))
