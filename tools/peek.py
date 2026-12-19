"""Looks into a running bot copy, read-only apart from write(). Addresses are given as at the preferred base 0x400000.

    py -3.13 tools/peek.py <pid> <address hex> [dwords]
"""
import ctypes
import ctypes.wintypes as w
import struct
import sys

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.OpenProcess.restype = ctypes.c_void_p
k.ReadProcessMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
k.CloseHandle.argtypes = [ctypes.c_void_p]
k.WriteProcessMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", w.DWORD), ("th32ModuleID", w.DWORD), ("th32ProcessID", w.DWORD), ("GlblcntUsage", w.DWORD),
                ("ProccntUsage", w.DWORD), ("modBaseAddr", ctypes.c_void_p), ("modBaseSize", w.DWORD),
                ("hModule", ctypes.c_void_p), ("szModule", ctypes.c_wchar * 256), ("szExePath", ctypes.c_wchar * 260)]


def base_of(pid):
    snap = k.CreateToolhelp32Snapshot(0x18, pid)
    entry = MODULEENTRY32W()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        ok = k.Module32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry))
        while ok:
            if entry.szModule.lower() == "mbtl.exe":
                return entry.modBaseAddr
            ok = k.Module32NextW(ctypes.c_void_p(snap), ctypes.byref(entry))
    finally:
        k.CloseHandle(snap)
    raise OSError("MBTL.exe not found in that process")


class Game:
    def __init__(self, pid):
        self.handle = k.OpenProcess(0x0438, False, pid)
        self.shift = base_of(pid) - 0x400000

    def read(self, address, size, fixed=True):
        """fixed: the address is inside MBTL.exe (moved by ASLR). Heap addresses are passed with fixed=False."""
        out = ctypes.create_string_buffer(size)
        if not k.ReadProcessMemory(self.handle, address + (self.shift if fixed else 0), out, size, None):
            raise OSError(f"could not read {address:#x}")
        return out.raw

    def write(self, address, data, fixed=True):
        """Only for the bot copies, and only while the match is held."""
        if not k.WriteProcessMemory(self.handle, address + (self.shift if fixed else 0), data, len(data), None):
            raise OSError(f"could not write {address:#x}")

    def dwords(self, address, count, fixed=True):
        return struct.unpack(f"<{count}I", self.read(address, 4 * count, fixed))


if __name__ == "__main__":
    game = Game(int(sys.argv[1]))
    print(hex(game.shift + 0x400000), [hex(v) for v in game.dwords(int(sys.argv[2], 16), int(sys.argv[3]) if len(sys.argv) > 3 else 8)])
