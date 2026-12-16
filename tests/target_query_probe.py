"""Fork a single-threaded process after warming the libc query interface."""
import ctypes
import os

from aks import Target


def main():
    original = Target.host()
    libc = ctypes.CDLL(None,use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong]*4
    libc.prctl.restype = ctypes.c_int
    child = os.fork()
    if child == 0:
        try:
            assert Target.host() == original
            assert libc.prctl(50,16,0,0,0) & 65535 == 16
            assert libc.prctl(63,32,0,0,0) & 65535 == 32
            observed = Target.host()
            assert (observed.sve_bits,observed.sme_bits) == (128,256)
        except BaseException:
            os._exit(1)
        os._exit(0)
    _,status = os.waitpid(child,0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert Target.host() == original
    print('TARGET_QUERY_FORK_PASS',flush=True)


if __name__ == '__main__': main()
