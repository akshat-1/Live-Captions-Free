"""Windows: capture one application's audio (WASAPI process loopback, Windows 10 2004 / 11).

    python -m lcf.sources.helpers.win_loopback --pid 1234   ->  16 kHz mono float32 on stdout

Uses ActivateAudioInterfaceAsync on the virtual "process loopback" device with the target process
(and its child processes: browsers play audio from a helper process). Only that app's sound is
captured; notification sounds and other apps are not. Exits when the process ends, so the engine
side re-resolves the app by name (same behaviour as pw-record on Linux).
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from ctypes import POINTER, Structure, byref, c_uint32, c_void_p, wintypes

import numpy as np

from lcf.sources.helpers import OUT_RATE, PcmWriter, Resampler

VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
VT_BLOB = 65
AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
WAVE_FORMAT_IEEE_FLOAT = 3


# fixed-width types: the layouts must match the Windows SDK (wintypes.DWORD is 8 bytes off Windows)
U16, U32 = ctypes.c_uint16, ctypes.c_uint32


class AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(Structure):
    _fields_ = [("TargetProcessId", U32), ("ProcessLoopbackMode", c_uint32)]


class AUDIOCLIENT_ACTIVATION_PARAMS(Structure):
    _fields_ = [("ActivationType", c_uint32), ("ProcessLoopbackParams", AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS)]


class BLOB(Structure):
    _fields_ = [("cbSize", U32), ("pBlobData", c_void_p)]


class PROPVARIANT(Structure):
    _fields_ = [("vt", U16), ("r1", U16), ("r2", U16), ("r3", U16), ("blob", BLOB)]   # 24 bytes on 64-bit


class WAVEFORMATEX(Structure):
    _pack_ = 1
    _layout_ = "ms"            # Windows layout; Python 3.14+ asks for it with _pack_ (older ones ignore it)
    _fields_ = [("wFormatTag", U16), ("nChannels", U16), ("nSamplesPerSec", U32), ("nAvgBytesPerSec", U32),
                ("nBlockAlign", U16), ("wBitsPerSample", U16), ("cbSize", U16)]


def float_format(rate: int, channels: int) -> WAVEFORMATEX:
    return WAVEFORMATEX(WAVE_FORMAT_IEEE_FLOAT, channels, rate, rate * channels * 4, channels * 4, 32, 0)


def activation_params(pid: int) -> tuple[AUDIOCLIENT_ACTIVATION_PARAMS, PROPVARIANT]:
    params = AUDIOCLIENT_ACTIVATION_PARAMS(
        AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(pid, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE))
    pv = PROPVARIANT()
    pv.vt = VT_BLOB
    pv.blob.cbSize = ctypes.sizeof(params)
    pv.blob.pBlobData = ctypes.cast(byref(params), c_void_p)
    return params, pv                                   # keep params alive while pv is used


def _interfaces():
    """COM interface declarations (comtypes); imported lazily so the module loads anywhere."""
    sys.coinit_flags = 0                                # COINIT_MULTITHREADED: the callback is agile
    import comtypes
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    class IAudioCaptureClient(IUnknown):
        _iid_ = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetBuffer", (["out"], POINTER(c_void_p), "data"),
                      (["out"], POINTER(c_uint32), "frames"), (["out"], POINTER(wintypes.DWORD), "flags"),
                      (["out"], POINTER(ctypes.c_uint64), "devpos"), (["out"], POINTER(ctypes.c_uint64), "qpc")),
            COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "frames")),
            COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "frames")),
        ]

    class IAudioClient(IUnknown):
        _iid_ = GUID("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Initialize", (["in"], c_uint32, "mode"), (["in"], wintypes.DWORD, "flags"),
                      (["in"], ctypes.c_int64, "duration"), (["in"], ctypes.c_int64, "period"),
                      (["in"], POINTER(WAVEFORMATEX), "fmt"), (["in"], POINTER(GUID), "session")),
            COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "frames")),
            COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(ctypes.c_int64), "latency")),
            COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "frames")),
            COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], c_uint32, "mode"),
                      (["in"], POINTER(WAVEFORMATEX), "fmt"), (["out"], POINTER(POINTER(WAVEFORMATEX)), "closest")),
            COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "fmt")),
            COMMETHOD([], HRESULT, "GetDevicePeriod", (["out"], POINTER(ctypes.c_int64), "default"),
                      (["out"], POINTER(ctypes.c_int64), "minimum")),
            COMMETHOD([], HRESULT, "Start"),
            COMMETHOD([], HRESULT, "Stop"),
            COMMETHOD([], HRESULT, "Reset"),
            COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wintypes.HANDLE, "event")),
            COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "iid"),
                      (["out"], POINTER(POINTER(IUnknown)), "service")),
        ]

    class IActivateAudioInterfaceAsyncOperation(IUnknown):
        _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetActivateResult", (["out"], POINTER(HRESULT), "result"),
                      (["out"], POINTER(POINTER(IUnknown)), "iface")),
        ]

    class IActivateAudioInterfaceCompletionHandler(IUnknown):
        _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
        _methods_ = [
            COMMETHOD([], HRESULT, "ActivateCompleted",
                      (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "op")),
        ]

    class IAgileObject(IUnknown):                       # marker: callable from any apartment
        _iid_ = GUID("{94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90}")
        _methods_ = []

    return comtypes, IAudioClient, IAudioCaptureClient, IActivateAudioInterfaceAsyncOperation, \
        IActivateAudioInterfaceCompletionHandler, IAgileObject


def open_process_loopback(pid: int, rate: int, channels: int):
    comtypes, IAudioClient, IAudioCaptureClient, IOp, IHandler, IAgile = _interfaces()
    from comtypes import COMObject
    comtypes.CoInitializeEx(0)

    class Handler(COMObject):
        _com_interfaces_ = [IHandler, IAgile]

        def __init__(self) -> None:
            super().__init__()
            self.done = threading.Event()

        def ActivateCompleted(self, op):              # noqa: N802 (COM name)
            self.done.set()
            return 0

    activate = ctypes.windll.Mmdevapi.ActivateAudioInterfaceAsync
    activate.argtypes = [wintypes.LPCWSTR, POINTER(comtypes.GUID), POINTER(PROPVARIANT),
                         POINTER(IHandler), POINTER(POINTER(IOp))]
    activate.restype = comtypes.HRESULT
    params, pv = activation_params(pid)
    handler = Handler()
    op = POINTER(IOp)()
    activate(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, byref(IAudioClient._iid_), byref(pv),
             handler.QueryInterface(IHandler), byref(op))
    if not handler.done.wait(5):
        raise TimeoutError("Windows did not answer the audio activation request")
    hr, unk = op.GetActivateResult()
    if hr != 0:
        raise OSError(f"process loopback activation failed (HRESULT 0x{hr & 0xFFFFFFFF:08X}); "
                      "needs Windows 10 version 2004 or newer")
    client = unk.QueryInterface(IAudioClient)
    fmt = float_format(rate, channels)
    client.Initialize(AUDCLNT_SHAREMODE_SHARED,
                      AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                      | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                      2_000_000, 0, byref(fmt), None)        # 200 ms buffer
    cap = client.GetService(byref(IAudioCaptureClient._iid_)).QueryInterface(IAudioCaptureClient)
    return client, cap, (handler, params, pv)


def run(pid: int, poll_s: float = 0.01) -> int:
    from lcf import platform
    try:                                                # ask for 16 kHz mono; Windows converts
        client, cap, keep = open_process_loopback(pid, OUT_RATE, 1)
        rs = Resampler(OUT_RATE, 1)
        channels = 1
    except Exception:                                   # COMError / OSError: use the mix format
        client, cap, keep = open_process_loopback(pid, 48000, 2)
        rs = Resampler(48000, 2)
        channels = 2
    out = PcmWriter()
    client.Start()
    last_check = time.monotonic()
    try:
        while True:
            n = cap.GetNextPacketSize()
            while n:
                data, frames, flags, _, _ = cap.GetBuffer()
                if flags & AUDCLNT_BUFFERFLAGS_SILENT or not data:
                    x = np.zeros(frames * channels, np.float32)
                else:
                    x = np.ctypeslib.as_array(ctypes.cast(data, POINTER(ctypes.c_float)),
                                              shape=(frames * channels,)).copy()
                cap.ReleaseBuffer(frames)
                out.write(rs.process(x))
                n = cap.GetNextPacketSize()
            out.pad()
            if time.monotonic() - last_check > 1.0:
                last_check = time.monotonic()
                if not platform.pid_alive(pid):
                    print(f"process {pid} ended", file=sys.stderr)
                    return 0
            time.sleep(poll_s)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    finally:
        try:
            client.Stop()
        except Exception:
            pass
        del keep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="win_loopback", description=__doc__)
    p.add_argument("--pid", type=int, required=True)
    a = p.parse_args(argv)
    if sys.platform != "win32":
        print("process loopback is Windows only", file=sys.stderr)
        return 2
    try:
        return run(a.pid)
    except Exception as e:                              # message ends up in the source's stderr tail
        print(f"capture failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
