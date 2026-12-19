# Mute or unmute copies of the game in the Windows volume mixer.
#   powershell -ExecutionPolicy Bypass -File tools\sound.ps1 mute            all training copies in E:\MeltyBlood-Bot\copies.txt
#   powershell -ExecutionPolicy Bypass -File tools\sound.ps1 unmute 1234     one copy, by process id
param([ValidateSet('mute', 'unmute', 'show')][string]$Do = 'show', [int[]]$Ids)
if (-not $Ids) { $Ids = Get-Content (Join-Path $(if ($env:MB_GAME) { $env:MB_GAME } else { 'E:\MeltyBlood-Bot' }) 'copies.txt') | Where-Object { $_.Trim() } | ForEach-Object { [int]$_ } }
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class Enumerator {}
[ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IDevices { [PreserveSig] int EnumAudioEndpoints(int flow, int state, out IDeviceList list); }
[ComImport, Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IDeviceList { [PreserveSig] int GetCount(out int count); [PreserveSig] int Item(int index, out IDevice device); }
[ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IDevice { [PreserveSig] int Activate(ref Guid id, int context, IntPtr settings, [MarshalAs(UnmanagedType.IUnknown)] out object result); }
[ComImport, Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IManager { int A(); int B(); [PreserveSig] int GetSessionEnumerator(out ISessions sessions); }
[ComImport, Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ISessions { [PreserveSig] int GetCount(out int count); [PreserveSig] int GetSession(int index, out ISession session); }
[ComImport, Guid("BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ISession { int A(); int B(); int C(); int D(); int E(); int F(); int G(); int H(); int I(); int J(); int K(); [PreserveSig] int GetProcessId(out int id); }
[ComImport, Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IVolume { [PreserveSig] int SetMasterVolume(float level, ref Guid context); [PreserveSig] int GetMasterVolume(out float level);
                    [PreserveSig] int SetMute(int mute, ref Guid context); [PreserveSig] int GetMute(out int mute); }
public static class Mixer {
    // change: 1 mute, 0 unmute, -1 only look
    public static List<string> Run(int[] ids, int change) {
        var found = new List<string>();
        IDeviceList devices; ((IDevices)new Enumerator()).EnumAudioEndpoints(0, 1, out devices);
        int count; devices.GetCount(out count);
        for (int d = 0; d < count; d++) {
            IDevice device; devices.Item(d, out device);
            var id = typeof(IManager).GUID; object raw;
            if (device.Activate(ref id, 23, IntPtr.Zero, out raw) != 0) continue;
            ISessions sessions; ((IManager)raw).GetSessionEnumerator(out sessions);
            int n; sessions.GetCount(out n);
            for (int s = 0; s < n; s++) {
                ISession session; sessions.GetSession(s, out session);
                int owner; session.GetProcessId(out owner);
                if (Array.IndexOf(ids, owner) < 0) continue;
                var volume = (IVolume)session; var none = Guid.Empty;
                if (change >= 0) volume.SetMute(change, ref none);
                int muted; volume.GetMute(out muted);
                found.Add(owner + (muted != 0 ? " muted" : " not muted"));
            }
        }
        return found;
    }
}
'@
$change = @{ mute = 1; unmute = 0; show = -1 }[$Do]
$found = [Mixer]::Run($Ids, $change)
$found
$Ids | Where-Object { $id = $_; -not ($found | Where-Object { $_ -like "$id *" }) } | ForEach-Object { "$_ has no sound open" }
