"""macOS: capture one application's audio with ScreenCaptureKit (macOS 13 Ventura or newer).

    python -m lcf.sources.helpers.mac_sck --pid 1234   ->  16 kHz mono float32 on stdout

ScreenCaptureKit can capture the sound of chosen applications only (no virtual audio driver). It
needs the "Screen & System Audio Recording" permission for the terminal / app that runs the
captions (System Settings > Privacy & Security); macOS asks the first time. The video side is set
to the smallest size and 1 frame per second and is ignored.
Exits when the app quits, so the engine side re-resolves the app by name.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time

import numpy as np

from lcf.sources.helpers import OUT_RATE, PcmWriter

PERMISSION_HINT = ("allow screen & system audio recording for this terminal/app in System Settings > "
                   "Privacy & Security, then try again")


def sample_buffer_pcm(sbuf, CM) -> np.ndarray:
    """float32 samples of an audio CMSampleBuffer (mono, as configured)."""
    bb = CM.CMSampleBufferGetDataBuffer(sbuf)
    if bb is None:
        return np.zeros(0, np.float32)
    n = CM.CMBlockBufferGetDataLength(bb)
    res = CM.CMBlockBufferCopyDataBytes(bb, 0, n, None)
    data = res[1] if isinstance(res, tuple) else res
    return np.frombuffer(bytes(data), np.float32).copy()


def run(pid: int) -> int:
    import objc
    import CoreMedia as CM
    import ScreenCaptureKit as SCK
    from Foundation import NSObject, NSRunLoop, NSDate
    import libdispatch

    from lcf import platform
    out = PcmWriter()
    lock = threading.Lock()

    got: dict = {}
    ready = threading.Event()

    def on_content(content, error):
        got["content"], got["error"] = content, error
        ready.set()

    SCK.SCShareableContent.getShareableContentWithCompletionHandler_(on_content)
    deadline = time.monotonic() + 15
    while not ready.is_set() and time.monotonic() < deadline:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
    if not ready.is_set():
        print(f"no answer from ScreenCaptureKit; {PERMISSION_HINT}", file=sys.stderr)
        return 1
    if got.get("error") is not None or got.get("content") is None:
        print(f"cannot list applications: {got.get('error')}; {PERMISSION_HINT}", file=sys.stderr)
        return 1
    content = got["content"]
    apps = [a for a in content.applications() if a.processID() == pid]
    if not apps:
        print(f"no application with pid {pid} is visible to ScreenCaptureKit", file=sys.stderr)
        return 1
    display = content.displays()[0]
    filt = SCK.SCContentFilter.alloc().initWithDisplay_includingApplications_exceptingWindows_(display, apps, [])
    cfg = SCK.SCStreamConfiguration.alloc().init()
    cfg.setCapturesAudio_(True)
    cfg.setSampleRate_(OUT_RATE)
    cfg.setChannelCount_(1)
    cfg.setExcludesCurrentProcessAudio_(True)
    cfg.setWidth_(2)
    cfg.setHeight_(2)
    cfg.setMinimumFrameInterval_(CM.CMTimeMake(1, 1))

    SCStreamOutput = objc.protocolNamed("SCStreamOutput")

    class Output(NSObject, protocols=[SCStreamOutput]):
        def stream_didOutputSampleBuffer_ofType_(self, stream, sbuf, kind):  # noqa: N802
            if kind != SCK.SCStreamOutputTypeAudio:
                return
            try:
                x = sample_buffer_pcm(sbuf, CM)
                with lock:
                    out.write(x)
            except BrokenPipeError:
                import os
                os._exit(0)

    output = Output.alloc().init()
    stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(filt, cfg, None)
    queue = libdispatch.dispatch_queue_create(b"lcf.audio", None)
    ok, err = stream.addStreamOutput_type_sampleHandlerQueue_error_(output, SCK.SCStreamOutputTypeAudio,
                                                                    queue, None)
    if not ok:
        print(f"cannot add audio output: {err}", file=sys.stderr)
        return 1
    started: dict = {}
    s_ready = threading.Event()

    def on_start(error):
        started["error"] = error
        s_ready.set()

    stream.startCaptureWithCompletionHandler_(on_start)
    s_ready.wait(10)
    if started.get("error") is not None:
        print(f"capture did not start: {started['error']}; {PERMISSION_HINT}", file=sys.stderr)
        return 1
    try:
        while platform.pid_alive(pid):
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
            with lock:
                out.pad()
        print(f"process {pid} ended", file=sys.stderr)
        return 0
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    finally:
        stream.stopCaptureWithCompletionHandler_(None)
        time.sleep(0.1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mac_sck", description=__doc__)
    p.add_argument("--pid", type=int, required=True)
    a = p.parse_args(argv)
    if sys.platform != "darwin":
        print("ScreenCaptureKit is macOS only", file=sys.stderr)
        return 2
    try:
        return run(a.pid)
    except Exception as e:
        print(f"capture failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
