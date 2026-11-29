$ErrorActionPreference = 'Continue'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class AudioStatus {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    class MMDeviceEnumeratorComObject {}

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator {
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IntPtr device);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice {
        int Activate(ref Guid iid, int clsCtx, IntPtr p, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
    }

    [Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioEndpointVolume {
        int GetMute(out bool mute);
        int GetMasterVolumeLevelScalar(out float level);
        int SetMute(bool mute, Guid g);
        int SetMasterVolumeLevelScalar(float level, Guid g);
    }

    public static string Get(int dataFlow) {
        try {
            var e = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
            IntPtr p;
            if (e.GetDefaultAudioEndpoint(dataFlow, 0, out p) != 0 || p == IntPtr.Zero) return "no-device";
            var d = (IMMDevice)Marshal.GetObjectForIUnknown(p);
            string id; d.GetId(out id);
            var g = new Guid("5CDF2C82-841E-4546-9722-0CF74078229A");
            object o; d.Activate(ref g, 7, IntPtr.Zero, out o);
            var v = (IAudioEndpointVolume)o;
            bool mute; float lvl;
            v.GetMute(out mute);
            v.GetMasterVolumeLevelScalar(out lvl);
            return string.Format("mute={0} volume={1:P0}", mute, lvl);
        } catch (Exception ex) { return "err:" + ex.Message; }
    }

    public static string SetMic100() {
        try {
            var e = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
            IntPtr p;
            if (e.GetDefaultAudioEndpoint(1, 0, out p) != 0 || p == IntPtr.Zero) return "no-device";
            var d = (IMMDevice)Marshal.GetObjectForIUnknown(p);
            var g = new Guid("5CDF2C82-841E-4546-9722-0CF74078229A");
            object o; d.Activate(ref g, 7, IntPtr.Zero, out o);
            var v = (IAudioEndpointVolume)o;
            v.SetMute(false, Guid.Empty);
            v.SetMasterVolumeLevelScalar(1.0f, Guid.Empty);
            bool mute; float lvl;
            v.GetMute(out mute);
            v.GetMasterVolumeLevelScalar(out lvl);
            return string.Format("set OK: mute={0} volume={1:P0}", mute, lvl);
        } catch (Exception ex) { return "err:" + ex.Message; }
    }
}
'@

Write-Output ("mic  : " + [AudioStatus]::Get(1))
Write-Output ("speak: " + [AudioStatus]::Get(0))
