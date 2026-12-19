// Starts the bot's copy of the game with melty.dll already inside it, before the game runs any code.
// Closes it again if the DLL does not load, because then nothing protects the Steam cloud save.
#include <windows.h>
#include <stdio.h>

int wmain(int argc, wchar_t** argv) {
    if (argc != 4) { fwprintf(stderr, L"usage: start <exe> <folder> <dll>\n"); return 2; }
    STARTUPINFOW si = {sizeof si};
    PROCESS_INFORMATION pi;
    wchar_t line[600];
    swprintf(line, 600, L"\"%s\"", argv[1]);
    if (!CreateProcessW(argv[1], line, 0, 0, FALSE, CREATE_SUSPENDED, 0, argv[2], &si, &pi)) {
        fwprintf(stderr, L"start failed %lu\n", GetLastError());
        return 1;
    }
    DWORD loaded = 0;
    size_t bytes = (wcslen(argv[3]) + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(pi.hProcess, 0, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (remote && WriteProcessMemory(pi.hProcess, remote, argv[3], bytes, 0)) {
        void* load = (void*)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW");
        HANDLE thread = CreateRemoteThread(pi.hProcess, 0, 0, (LPTHREAD_START_ROUTINE)load, remote, 0, 0);
        if (thread && WaitForSingleObject(thread, 15000) == WAIT_OBJECT_0) GetExitCodeThread(thread, &loaded);
    }
    if (!loaded) {
        TerminateProcess(pi.hProcess, 1);
        fwprintf(stderr, L"the hook did not load, so the game was closed again\n");
        return 1;
    }
    ResumeThread(pi.hThread);
    printf("%lu\n", pi.dwProcessId);
    return 0;
}
