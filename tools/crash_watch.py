"""Attach to running copies and write down why one disappears: the error, where it happened, and the exit code.

    py -3.13 tools/crash_watch.py <log file> <pid> [pid ...]

Attached as a debugger that lets go of the game when it ends itself. Create a file named <log file>.stop to end it.
"""
import ctypes
import ctypes.wintypes as w
import pathlib
import sys
import threading
import time

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.OpenThread.restype = k.OpenProcess.restype = w.HANDLE
CONTINUE, NOT_HANDLED = 0x00010002, 0x80010001
BREAK = (0x80000003, 0x4000001F)
QUIET = BREAK + (0x406D1388, 0x40010006, 0x4001000A)       # breakpoints, thread names, debug text


class Record(ctypes.Structure):
    pass


Record._fields_ = [("code", w.DWORD), ("flags", w.DWORD), ("next", ctypes.c_void_p), ("address", ctypes.c_void_p),
                   ("count", w.DWORD), ("info", ctypes.c_size_t * 15)]


class Error(ctypes.Structure):
    _fields_ = [("record", Record), ("first", w.DWORD)]


class Detail(ctypes.Union):
    _fields_ = [("exception", Error), ("exit_code", w.DWORD), ("file", w.HANDLE), ("room", ctypes.c_byte * 160)]


class Event(ctypes.Structure):
    _fields_ = [("kind", w.DWORD), ("pid", w.DWORD), ("tid", w.DWORD), ("detail", Detail)]


class Context32(ctypes.Structure):
    _fields_ = [("flags", w.DWORD), ("debug", w.DWORD * 6), ("float", ctypes.c_byte * 112), ("seg", w.DWORD * 4),
                ("edi", w.DWORD), ("esi", w.DWORD), ("ebx", w.DWORD), ("edx", w.DWORD), ("ecx", w.DWORD), ("eax", w.DWORD),
                ("ebp", w.DWORD), ("eip", w.DWORD), ("cs", w.DWORD), ("eflags", w.DWORD), ("esp", w.DWORD), ("ss", w.DWORD),
                ("extended", ctypes.c_byte * 512)]


def registers(tid, process):
    handle = k.OpenThread(0x0048, False, tid)
    context = Context32(flags=0x00010007)
    k.Wow64GetThreadContext(w.HANDLE(handle), ctypes.byref(context))
    k.CloseHandle(w.HANDLE(handle))
    stack = (w.DWORD * 64)()
    k.ReadProcessMemory(w.HANDLE(process), ctypes.c_void_p(context.esp), stack, 256, None)
    names = ("eip", "esp", "ebp", "eax", "ebx", "ecx", "edx", "esi", "edi")
    return " ".join(f"{n}={getattr(context, n):x}" for n in names) + "\n    stack " + " ".join(f"{v:x}" for v in stack)


def follow(pid, say, stop):
    """One thread for each copy: debug events come to the thread that attached."""
    if not k.DebugActiveProcess(pid):
        return say(f"{pid} could not attach, error {ctypes.get_last_error()}")
    k.DebugSetProcessKillOnExit(False)
    process = k.OpenProcess(0x1F0FFF, False, pid)
    say(f"{pid} attached")
    event, seen = Event(), {}
    while not stop.exists():
        if not k.WaitForDebugEvent(ctypes.byref(event), 500):
            continue
        answer = CONTINUE
        if event.kind == 1:
            error, first = event.detail.exception.record, event.detail.exception.first
            if error.code not in BREAK:
                answer = NOT_HANDLED
            key = (error.code, error.address, first)
            seen[key] = seen.get(key, 0) + 1
            if error.code not in QUIET and (seen[key] <= 2 or not first):
                say(f"{pid} {'first' if first else 'FATAL'} exception {error.code:x} at {error.address or 0:x} thread "
                    f"{event.tid} info {[hex(v) for v in error.info[:min(error.count, 4)]]}\n    {registers(event.tid, process)}")
        elif event.kind == 3 or event.kind == 6:
            if event.detail.file:
                k.CloseHandle(w.HANDLE(event.detail.file))
        elif event.kind == 5:
            say(f"{pid} ENDED with exit code {event.detail.exit_code:x} on thread {event.tid}\n    {registers(event.tid, process)}")
        kind = event.kind
        k.ContinueDebugEvent(event.pid, event.tid, answer)
        if kind == 5:
            return
    k.DebugActiveProcessStop(pid)
    say(f"{pid} let go")


if __name__ == "__main__":
    path = pathlib.Path(sys.argv[1])
    stop = pathlib.Path(str(path) + ".stop")
    stop.unlink(missing_ok=True)
    lock = threading.Lock()

    def say(text):
        with lock, open(path, "a", encoding="utf-8") as out:
            print(time.strftime("%H:%M:%S"), text, file=out)

    threads = [threading.Thread(target=follow, args=(int(p), say, stop)) for p in sys.argv[2:]]
    [t.start() for t in threads]
    [t.join() for t in threads]
