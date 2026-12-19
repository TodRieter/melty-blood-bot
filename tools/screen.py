"""Keys and pictures for the bot copy's window. Only used to get through the menus, with the user's OK.

    py -3.13 tools/screen.py <pid> <picture.png> [words...]     words: key names, or wN to wait N seconds
"""
import ctypes
import ctypes.wintypes as w
import sys
import time

from PIL import ImageGrab

u, k = ctypes.windll.user32, ctypes.windll.kernel32
u.SetProcessDPIAware()
u.GetForegroundWindow.restype = ctypes.c_void_p
KEYS = {"enter": 0x0D, "esc": 0x1B, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "space": 0x20, "tab": 9,
        **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"}, **{f"f{i}": 0x6F + i for i in range(1, 13)}}


def idle():
    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]
    info = Info(8, 0)
    u.GetLastInputInfo(ctypes.byref(info))
    return ((k.GetTickCount() - info.time) & 0xFFFFFFFF) / 1000


def window_of(pid):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(window, _):
        owner = ctypes.c_ulong()
        u.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(owner))
        if owner.value == pid and u.IsWindowVisible(ctypes.c_void_p(window)):
            found.append(window)
        return True
    u.EnumWindows(visit, 0)
    return found[0] if found else None


def desktop():
    u.GetShellWindow.restype = ctypes.c_void_p
    return u.GetShellWindow()


def front(window):
    if u.GetForegroundWindow() == window:
        return True
    u.keybd_event(0x12, 0, 0, 0)          # Windows only lets a program that just had input change the front window
    u.SetForegroundWindow(ctypes.c_void_p(window))
    u.keybd_event(0x12, 0, 2, 0)
    time.sleep(0.3)
    return u.GetForegroundWindow() == window


def press(window, word, hold=0.08):
    if u.GetForegroundWindow() != window:
        raise SystemExit("another window is in front, so I stopped pressing keys")
    code = KEYS[word]
    extended = int(0x25 <= code <= 0x28)
    scan = u.MapVirtualKeyW(code, 0)
    u.keybd_event(code, scan, extended, 0)
    time.sleep(hold)
    u.keybd_event(code, scan, extended | 2, 0)
    time.sleep(0.15)


def picture(window, path):
    area, corner = w.RECT(), w.POINT(0, 0)
    u.GetClientRect(ctypes.c_void_p(window), ctypes.byref(area))
    u.ClientToScreen(ctypes.c_void_p(window), ctypes.byref(corner))
    ImageGrab.grab((corner.x, corner.y, corner.x + area.right, corner.y + area.bottom), all_screens=True).save(path)


if __name__ == "__main__":
    pid, path, words = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    window = window_of(pid)
    if not window:
        raise SystemExit("no window")
    if not front(window):
        raise SystemExit("could not bring the window to the front")
    for word in words:
        if word[0] == "w" and word[1:].replace(".", "").isdigit():
            time.sleep(float(word[1:]))
        else:
            press(window, word)
    picture(window, path)
    print("idle before:", round(idle(), 1), "saved", path)
