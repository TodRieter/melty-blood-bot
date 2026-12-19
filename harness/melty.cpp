// Runs inside the bot's own copy of MBTL.exe. Started by start.exe, before the game's first instruction.
//
// 1. Keeps the copy from changing anything on the Steam account: cloud writes, achievements, stats and
//    leaderboard uploads are answered but not carried out.
// 2. Save, rewind and replay test. Commands and results go through the shared memory "MeltyBot-<pid>".
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef unsigned char u8;
typedef unsigned int u32;

enum { IDLE = 0, RECORD = 1, REPLAY = 2, SAVE_ONLY = 3, PLAY = 4 };
enum { MAX_FRAMES = 40000, SAVE_BYTES = 0x100000, PARTS = 64, EXTRAS = 64 };

struct Shared {
    u32 magic, version;
    volatile u32 ticks;             // frame steps seen
    volatile u32 caller;            // return address of the last step, at the preferred base
    volatile u32 flags;             // the three flag bytes of the last step
    volatile u32 command, frames, random, seed;
    volatile u32 done;              // commands finished
    volatile u32 result;            // 0 fine, otherwise an error number
    volatile u32 save_size, replay_us, pads, pad_misses, part2;
    volatile u32 pad[2][2];         // last direction and buttons of each player
    volatile u32 blocked;           // Steam writes that were stopped
    volatile u32 ready;             // 1 once the Steam blocks are in place
    volatile u32 draw;              // replay with the draw flag on
    volatile u32 dump;              // after a replay, also write the game's static data to <path>.mem
    volatile u32 detail;            // what goes to the file for every frame: 0 whole save, 1 a hash of each part, 2 nothing
    volatile u32 at;                // frames done in the current run
    volatile u32 keep;              // PLAY starts from the save of the last run instead of from now
    volatile u32 back;              // go back to the first save when the run is over, so the match on screen goes on
    volatile u32 extras;            // dwords outside the save that are rewound too, at the preferred base
    u32 extra[EXTRAS];
    u32 part_site[PARTS];           // the calls inside the save function, one for each part of the save
    u32 round[32];                  // frames of the run on which a round was set up (4FD160)
    char path[260];                 // where the saves of a run go
};

struct Pad { u32 direction, buttons, seen; };

static Shared* shared;
static u8* base;
static int mode, at;
static FILE* out;
static u8 first[SAVE_BYTES], scratch[SAVE_BYTES];
static Pad pads[MAX_FRAMES][2];
static u32 rng;
static u32 extra_value[EXTRAS];
static u32 part_at[PARTS];         // where each part of the latest save starts

static u8* A(u32 address) { return base + (address - 0x400000); }
static u32& D(u32 address) { return *(u32*)A(address); }

// ---- the game's own functions ----

static void* step_gate;             // the first bytes of 4FD3A0, then a jump back

static u32 save_to(u8* buffer) {
    typedef u32(__stdcall* Save)(u32, void*, u32);
    return ((Save)A(0x589940))(0, buffer, 0);
}
static void load_from(u8* buffer) {
    typedef u32(__stdcall* Load)(u32, void*, u32);
    ((Load)A(0x5893D0))(0, buffer, 0);
}
static void whole_frame(u8* flags) {
    typedef int(__fastcall* Step)(void*);
    ((Step)step_gate)(flags);
    if (D(0xC0BDDC)) {
        if (shared->part2 < 32) shared->round[shared->part2] = at;
        shared->part2++;
        typedef int(*Part2)();
        ((Part2)A(0x4FD160))();
    }
    ((Step)A(0x4FBE70))(flags);
}

static u32 hash(const u8* p, u32 n) {
    u32 h = 2166136261u;
    for (; n >= 4; n -= 4, p += 4) h = _rotl((h ^ *(const u32*)p) * 2654435761u, 13);
    while (n--) h = (h ^ *p++) * 16777619u;
    return h;
}

static void write_state() {
    if (shared->detail == 2) return;
    u32 size = save_to(scratch);
    shared->save_size = size;
    if (shared->detail == 1) {
        u32 line[1 + PARTS] = {size};
        for (int i = 0; i < PARTS; i++) {
            u32 from = part_at[i] - (u32)scratch, to = size;
            if (from >= size) continue;
            for (int j = 0; j < PARTS; j++) {
                u32 other = part_at[j] - (u32)scratch;
                if (other > from && other < to) to = other;
            }
            line[1 + i] = hash(scratch + from, to - from) | 1;
        }
        fwrite(line, 4, 1 + PARTS, out);
        return;
    }
    fwrite(&size, 4, 1, out);
    fwrite(scratch, 1, size, out);
    u32 starts[PARTS];
    for (int i = 0; i < PARTS; i++) {
        u32 offset = part_at[i] - (u32)scratch;
        starts[i] = offset < size ? offset : 0xFFFFFFFF;
    }
    fwrite(starts, 4, PARTS, out);
}

// ---- the environment for training: hold the match, save, load, run frames with given inputs ----
//
// Python sets hold, the hook then keeps the game thread inside the frame step and does one command each
// time the event MeltyEnvCmd-<pid> is set, answering with MeltyEnvDone-<pid>. Nothing is drawn meanwhile.

enum { ENV_SAVE = 1, ENV_LOAD = 2, ENV_RUN = 3, ENV_VIEW = 4 };
enum { SLOTS = 64, SLOT_BYTES = 0x80000, RUN_MAX = 4096, REGIONS = 8, VIEW_BYTES = 0x40000 };
enum { ACTORS = 0xCAAD04, ACTOR_MAX = 40, ACTOR_BYTES = 0x500 };   // the game's list of everything that acts: {entries, ?, count}

struct Env {
    u32 magic, version;
    volatile u32 hold;              // 1: stay in the step and wait for commands, 0: let the game go on
    volatile u32 holding;           // the hook is waiting for commands
    volatile u32 command, slot, count;
    volatile u32 sequence;          // commands done
    volatile u32 status;            // 0 fine, otherwise an error number
    volatile u32 ran;               // frames run by the last RUN
    volatile u32 rounds;            // rounds set up during the last RUN, which stops after one
    volatile u32 size;              // size of the save in the slot
    u32 manual;                     // bit per player: not the game's CPU, after every load and run (byte 6 of the player)
    u32 regions;                    // memory copied to view after every command, at the preferred base
    u32 region[REGIONS][2];         // address, length
    u32 input[RUN_MAX][2];          // per frame and player: direction | buttons << 8
    u8 view[VIEW_BYTES];
    u32 actors;                     // how many actors follow, after the regions
    u32 actor_at[ACTOR_MAX];        // their addresses
    u8 actor[ACTOR_MAX][ACTOR_BYTES];
    // Live play (version 4): the game runs and draws as normal, and the players in manual take these inputs.
    volatile u32 live;
    volatile u32 live_from;         // the frame the four inputs below start on; later frames repeat the last one
    volatile u32 live_input[4][2];  // direction | buttons << 8, per player
    volatile u32 frames;            // counted in live play: the frame about to run. view shows the one before it
    volatile u32 viewing;           // 1 while view is being written
};

static Env* env;
static HANDLE env_cmd, env_done;
static u8* slots[SLOTS];
static u32 slot_size[SLOTS], slot_extra[SLOTS][EXTRAS];
static int env_frame = -1;          // frame of the current RUN, or -1

enum { PLAYER = 0x10F9340, PLAYER_BYTES = 0xC44 };

static void env_manual() {
    for (u32 p = 0; p < 2; p++)
        if (env->manual >> p & 1) A(PLAYER + p * PLAYER_BYTES)[6] = 0;
}

static void env_view() {
    u32 at_ = 0;
    for (u32 i = 0; i < env->regions && i < REGIONS; i++) {
        u32 n = env->region[i][1];
        if (at_ + n > VIEW_BYTES) break;
        memcpy(env->view + at_, A(env->region[i][0]), n);
        at_ += n;
    }
    u32* entries = *(u32**)A(ACTORS);
    u32 count = D(ACTORS + 8), kept = 0;
    for (u32 i = 0; entries && i < count && kept < ACTOR_MAX; i++) {
        u8* actor = (u8*)entries[2 * i];
        if (!actor) continue;
        env->actor_at[kept] = (u32)actor;
        memcpy(env->actor[kept++], actor, ACTOR_BYTES);
    }
    env->actors = kept;
}

static u32 env_do(u32 command) {
    u32 slot = env->slot;
    if (command == ENV_SAVE || command == ENV_LOAD) {
        if (slot >= SLOTS) return 1;
        if (!slots[slot]) slots[slot] = (u8*)VirtualAlloc(0, SLOT_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!slots[slot]) return 2;
    }
    if (command == ENV_SAVE) {
        u32 size = save_to(scratch);
        if (size > SLOT_BYTES) return 3;
        memcpy(slots[slot], scratch, size);
        slot_size[slot] = env->size = size;
        for (u32 i = 0; i < shared->extras; i++) slot_extra[slot][i] = D(shared->extra[i]);
    } else if (command == ENV_LOAD) {
        if (!slot_size[slot]) return 4;
        memcpy(scratch, slots[slot], slot_size[slot]);
        load_from(scratch);
        for (u32 i = 0; i < shared->extras; i++) D(shared->extra[i]) = slot_extra[slot][i];
        env_manual();
    } else if (command == ENV_RUN) {
        env_manual();
        u32 count = env->count;
        if (count > RUN_MAX) return 5;
        u8 resimulate[4] = {1, 0, 0, 0};
        u32 before = shared->part2;
        env->ran = 0;
        for (env_frame = 0; env_frame < (int)count; env_frame++) {
            whole_frame(resimulate);
            env->ran++;
            if (shared->part2 != before) break;     // a new round was set up: let Python decide what next
        }
        env_frame = -1;
        env->rounds = shared->part2 - before;
    } else if (command != ENV_VIEW) {
        return 6;
    }
    env_view();
    return 0;
}

static void env_hold() {
    env->holding = 1;
    while (env->hold) {
        if (WaitForSingleObject(env_cmd, 100) != WAIT_OBJECT_0) continue;
        env->status = env_do(env->command);
        env->sequence++;
        SetEvent(env_done);
    }
    env->holding = 0;
}

static bool env_set_up() {
    char name[64];
    sprintf(name, "MeltyEnv-%lu", GetCurrentProcessId());
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, 0, PAGE_READWRITE, 0, sizeof(Env), name);
    if (!map) return false;
    env = (Env*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Env));
    sprintf(name, "MeltyEnvCmd-%lu", GetCurrentProcessId());
    env_cmd = CreateEventA(0, FALSE, FALSE, name);
    sprintf(name, "MeltyEnvDone-%lu", GetCurrentProcessId());
    env_done = CreateEventA(0, FALSE, FALSE, name);
    if (!env || !env_cmd || !env_done) return false;
    env->version = 4;
    env->magic = 0x564E454D;
    return true;
}

// ---- inputs ----

static u32 next_random() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static void __cdecl read_pad(u32 player, u32* direction, u32* buttons) {
    void* original = A(0x50F680);
    __asm {
        mov eax, original
        mov ecx, player
        mov edx, direction
        push buttons
        call eax
        add esp, 4
    }
    if (player > 1) return;
    if (env_frame >= 0 || (env->live && mode == IDLE && (env->manual >> player & 1))) {
        u32 given;
        if (env_frame >= 0) given = env->input[env_frame][player];
        else {
            int index = (int)(env->frames - env->live_from);
            given = env->live_input[index < 0 ? 3 : index > 3 ? 3 : index][player];
        }
        *direction = given & 0xFF;
        *buttons = given >> 8;
        shared->pad[player][0] = *direction;
        shared->pad[player][1] = *buttons;
        return;
    }
    if (mode == RECORD && at < MAX_FRAMES) {
        Pad& p = pads[at][player];
        if (shared->random) {
            static const u8 ways[] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 6, 4, 2};
            static Pad held[2];
            static u32 left[2];
            if (at == 0) left[player] = 0;
            if (!left[player]) {
                held[player].direction = ways[next_random() % sizeof ways];
                held[player].buttons = next_random() % 3 ? 1u << (next_random() % 4) : 0;
                left[player] = 2 + next_random() % 10;
            }
            left[player]--;
            *direction = held[player].direction;
            *buttons = held[player].buttons;
        }
        p.direction = *direction; p.buttons = *buttons; p.seen++;
        shared->pads++;
    } else if (mode == REPLAY && at < MAX_FRAMES) {
        Pad& p = pads[at][player];
        if (!p.seen) shared->pad_misses++;
        *direction = p.direction; *buttons = p.buttons;
        shared->pads++;
    }
    shared->pad[player][0] = *direction;
    shared->pad[player][1] = *buttons;
}

__declspec(naked) static void pad_gate() {
    __asm {
        push dword ptr [esp + 4]
        push edx
        push ecx
        call read_pad
        add esp, 12
        ret
    }
}

// ---- commands, looked at before every frame ----

static bool open_out() {
    out = fopen(shared->path, "wb");
    if (!out) { shared->result = 2; return false; }
    setvbuf(out, 0, _IOFBF, 1 << 20);
    return true;
}
static void finish(u32 result) {
    if (out) { fclose(out); out = 0; }
    mode = IDLE;
    shared->result = result;
    shared->command = IDLE;
    shared->done++;
}

static void __cdecl before_step(u8* flags, u32 caller) {
    shared->ticks++;
    shared->caller = caller - (u32)base + 0x400000;
    shared->flags = flags[0] | flags[1] << 8 | flags[2] << 16;
    if (env->hold && mode == IDLE) env_hold();
    if (env->live && mode == IDLE) {
        env_manual();
        env->viewing = 1;
        env_view();
        env->frames++;
        env->viewing = 0;
    }
    if (mode == RECORD) {
        shared->at = ++at;
        write_state();
        if (at >= (int)shared->frames) finish(0);
        return;
    }
    u32 command = shared->command;
    if (command == IDLE) return;
    shared->result = 0;
    if (command == SAVE_ONLY) {
        shared->save_size = save_to(scratch);
        finish(0);
    } else if (command == RECORD) {
        if (shared->frames > MAX_FRAMES) { finish(1); return; }
        if (!open_out()) { finish(2); return; }
        memset(pads, 0, sizeof pads);
        shared->pads = 0;
        rng = shared->seed ? shared->seed : 1;
        save_to(first);
        for (u32 i = 0; i < shared->extras; i++) extra_value[i] = D(shared->extra[i]);
        write_state();
        at = 0;
        mode = RECORD;              // the first recorded frame is the one about to run
    } else if (command == REPLAY || command == PLAY) {
        if (shared->frames > MAX_FRAMES) { finish(1); return; }
        if (!open_out()) { finish(2); return; }
        shared->pads = shared->pad_misses = shared->part2 = 0;
        if (command == PLAY) {
            memset(pads, 0, sizeof pads);
            shared->random = 1;
            rng = shared->seed ? shared->seed : 1;
        }
        if (command == PLAY && !shared->keep) {
            save_to(first);
            for (u32 i = 0; i < shared->extras; i++) extra_value[i] = D(shared->extra[i]);
        }
        load_from(first);
        for (u32 i = 0; i < shared->extras; i++) D(shared->extra[i]) = extra_value[i];
        mode = command == PLAY ? RECORD : REPLAY;
        u8 resimulate[4] = {1, (u8)(shared->draw != 0), 0, 0};
        LARGE_INTEGER hz, t0, t1;
        QueryPerformanceFrequency(&hz);
        LONGLONG spent = 0;
        write_state();
        for (at = 0; at < (int)shared->frames;) {
            QueryPerformanceCounter(&t0);
            whole_frame(resimulate);
            QueryPerformanceCounter(&t1);
            spent += t1.QuadPart - t0.QuadPart;
            shared->at = ++at;
            write_state();
        }
        shared->replay_us = (u32)(spent * 1000000 / hz.QuadPart);
        if (shared->back) {
            load_from(first);
            for (u32 i = 0; i < shared->extras; i++) D(shared->extra[i]) = extra_value[i];
        }
        if (shared->dump) {
            char name[300];
            sprintf(name, "%s.mem", shared->path);
            if (FILE* f = fopen(name, "wb")) {
                fwrite(A(0xA1C000), 1, 0x364C000 - 0xA1C000, f);
                fclose(f);
            }
        }
        finish(0);
    } else {
        finish(3);
    }
}

__declspec(naked) static void step_hook() {
    __asm {
        push ecx
        push dword ptr [esp + 4]
        push ecx
        call before_step
        add esp, 8
        pop ecx
        jmp dword ptr [step_gate]
    }
}

// ---- Steam: look, but change nothing ----

static int __fastcall yes4(void*, void*, u32) { shared->blocked++; return 1; }
static int __fastcall yes8(void*, void*, u32, u32) { shared->blocked++; return 1; }
static int __fastcall yes12(void*, void*, u32, u32, u32) { shared->blocked++; return 1; }
static int __fastcall yes16(void*, void*, u32, u32, u32, u32) { shared->blocked++; return 1; }
static int __fastcall yes0(void*, void*) { shared->blocked++; return 1; }
static unsigned __int64 __fastcall none4(void*, void*, u32) { shared->blocked++; return 0; }
static unsigned __int64 __fastcall none12(void*, void*, u32, u32, u32) { shared->blocked++; return 0; }
static unsigned __int64 __fastcall none16(void*, void*, u32, u32, u32, u32) { shared->blocked++; return 0; }
static unsigned __int64 __fastcall none24(void*, void*, u32, u32, u32, u32, u32, u32) { shared->blocked++; return 0; }

struct Stub { int slot; void* with; };

static const Stub storage[] = {
    {0, yes12}, {2, none12}, {5, yes4}, {6, yes4}, {7, none4}, {8, yes8},
    {9, none4}, {10, yes16}, {11, yes8}, {12, yes8}};
static const Stub stats[] = {
    {3, yes8}, {4, yes8}, {5, yes16}, {7, yes4}, {8, yes4}, {10, yes0}, {15, yes12}, {21, yes4},
    {31, none24}, {32, none16}};

static void patch_table(void* object, const Stub* stubs, int count) {
    void** table = *(void***)object;
    for (int i = 0; i < count; i++) {
        DWORD old;
        if (table[stubs[i].slot] == stubs[i].with) continue;
        VirtualProtect(&table[stubs[i].slot], 4, PAGE_READWRITE, &old);
        table[stubs[i].slot] = stubs[i].with;
        VirtualProtect(&table[stubs[i].slot], 4, old, &old);
    }
}

typedef void*(__cdecl* Find)(u32, const char*);
static Find real_find;

static void* __cdecl find_interface(u32 user, const char* name) {
    void* object = real_find(user, name);
    if (object && !strcmp(name, "STEAMREMOTESTORAGE_INTERFACE_VERSION014"))
        patch_table(object, storage, sizeof storage / sizeof *storage);
    else if (object && !strcmp(name, "STEAMUSERSTATS_INTERFACE_VERSION012"))
        patch_table(object, stats, sizeof stats / sizeof *stats);
    else if (object && (!strncmp(name, "STEAMREMOTESTORAGE", 18) || !strncmp(name, "STEAMUSERSTATS", 14)))
        return 0;                   // a version this file does not know: better none than an unguarded one
    return object;
}

// ---- setting up ----

static void put(void* at_, const void* bytes, int n) {
    DWORD old;
    VirtualProtect(at_, n, PAGE_EXECUTE_READWRITE, &old);
    memcpy(at_, bytes, n);
    VirtualProtect(at_, n, old, &old);
    FlushInstructionCache(GetCurrentProcess(), at_, n);
}
static void jump(u8* from, void* to, u8 opcode) {
    u8 code[5] = {opcode};
    *(u32*)(code + 1) = (u32)to - (u32)from - 5;
    put(from, code, 5);
}

// Every call inside the save function goes through a stub that notes where that part is written.
static void map_parts() {
    u8* stubs = (u8*)VirtualAlloc(0, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    static const u32 sites[] = {0x58994a, 0x589953, 0x589960, 0x58996d, 0x58997b, 0x589989, 0x589992, 0x5899a0, 0x5899dd, 0x5899e6, 0x5899ef, 0x5899f8, 0x589a01, 0x589a0a, 0x589a18, 0x589a27, 0x589a90, 0x589acd, 0x589ade, 0x589aeb, 0x589af9, 0x589b02, 0x589b38, 0x589b42, 0x589b4c, 0x589bb1, 0x589bbb, 0x589bc5, 0x589bcf, 0x589bd8, 0x589be8, 0x589bf2, 0x589bfb, 0x589c16};
    for (int i = 0; i < (int)(sizeof sites / 4) && i < PARTS; i++) {
        u8* call = A(sites[i]);
        u8* target = call + 5 + *(int*)(call + 1);
        u8* s = stubs + 32 * i;
        // push eax; mov eax,[esp+8]; mov [part_at+i],eax; pop eax; jmp target
        u8 code[] = {0x50, 0x8B, 0x44, 0x24, 0x08, 0xA3, 0, 0, 0, 0, 0x58};
        *(u32*)(code + 6) = (u32)&part_at[i];
        memcpy(s, code, sizeof code);
        jump(s + sizeof code, target, 0xE9);
        jump(call, s, 0xE8);
        shared->part_site[i] = target - base + 0x400000;
    }
}

static bool set_up() {
    base = (u8*)GetModuleHandleA(0);
    char name[64];
    sprintf(name, "MeltyBot-%lu", GetCurrentProcessId());
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, 0, PAGE_READWRITE, 0, sizeof(Shared), name);
    if (!map) return false;
    shared = (Shared*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shared));
    if (!shared) return false;

    // Only the build that was read. After an update the addresses are wrong, so do nothing at all.
    static const u8 step[5] = {0x55, 0x8B, 0xEC, 0x51, 0x53}, pad_call[5] = {0xE8, 0xE1, 0x04, 0x00, 0x00};
    if (memcmp(A(0x4FD3A0), step, 5) || memcmp(A(0x50F19A), pad_call, 5)) return false;

    real_find = (Find)GetProcAddress(GetModuleHandleA("steam_api.dll"), "SteamInternal_FindOrCreateUserInterface");
    if (!real_find || D(0x89861C) != (u32)real_find) return false;
    void* guard = (void*)find_interface;
    put(A(0x89861C), &guard, 4);

    u8* gate = (u8*)VirtualAlloc(0, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    memcpy(gate, step, 5);
    jump(gate + 5, A(0x4FD3A5), 0xE9);
    step_gate = gate;
    jump(A(0x4FD3A0), step_hook, 0xE9);
    jump(A(0x50F19A), pad_gate, 0xE8);

    map_parts();
    if (!env_set_up()) return false;
    shared->version = 5;
    shared->ready = 1;
    shared->magic = 0x544C454D;
    return true;
}

BOOL WINAPI DllMain(HINSTANCE, DWORD why, void*) {
    if (why == DLL_PROCESS_ATTACH) return set_up();     // failing here makes start.exe close the game again
    return TRUE;
}
