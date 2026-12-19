// Loads determinism.dll into a running 32-bit SkullGirls.exe.
#include <windows.h>
#include <stdio.h>

int wmain(int argc, wchar_t** argv) {
    if (argc != 3) {
        fwprintf(stderr, L"usage: inject <pid> <dll>\n");
        return 2;
    }
    DWORD pid = static_cast<DWORD>(_wtoi(argv[1]));
    const wchar_t* path = argv[2];
    HANDLE process = OpenProcess(
        PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ,
        FALSE, pid);
    if (!process) {
        fwprintf(stderr, L"open %lu\n", GetLastError());
        return 1;
    }
    size_t bytes = (wcslen(path) + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(process, 0, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote || !WriteProcessMemory(process, remote, path, bytes, 0)) {
        fwprintf(stderr, L"write %lu\n", GetLastError());
        return 1;
    }
    FARPROC load = GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW");
    HANDLE thread = CreateRemoteThread(process, 0, 0, reinterpret_cast<LPTHREAD_START_ROUTINE>(load), remote, 0, 0);
    if (!thread) {
        fwprintf(stderr, L"thread %lu\n", GetLastError());
        return 1;
    }
    WaitForSingleObject(thread, 8000);
    DWORD code = 0;
    GetExitCodeThread(thread, &code);
    fwprintf(stdout, L"loaded %lu\n", code);
    return code ? 0 : 1;
}
