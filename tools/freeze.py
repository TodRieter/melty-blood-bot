"""Stops and continues whole copies of the game.   py -3.13 tools/freeze.py stop|go <pid> ..."""
import ctypes
import sys


def switch(pid, stop):
    k, n = ctypes.windll.kernel32, ctypes.windll.ntdll
    k.OpenProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(k.OpenProcess(0x0800, False, pid))
    (n.NtSuspendProcess if stop else n.NtResumeProcess)(handle)
    k.CloseHandle(handle)


if __name__ == "__main__":
    for pid in sys.argv[2:]:
        switch(int(pid), sys.argv[1] == "stop")
