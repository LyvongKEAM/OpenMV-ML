"""
Talk to the OpenMV camera from the PC with OpenMV's official Python library (pip install openmv,
firmware 5.x). Used for live preview, capturing training images, and running scripts on the board.

A "Simulated camera" is included so the app can be used and tested without a board.
"""
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

SIMULATED = "Simulated camera"

STREAM_SCRIPT = """
import csi
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.{pixformat})
cam.framesize(csi.QVGA)
cam.snapshot(time=1000)
while True:
    cam.snapshot()
"""


def list_ports():
    """Serial ports, OpenMV cameras first. Returns [(device, description)]."""
    ports = []
    try:
        from serial.tools import list_ports as lp
        for p in lp.comports():
            desc = p.description or ""
            is_omv = "openmv" in (desc + (p.manufacturer or "")).lower() or p.vid in (0x37C5, 0x1209)
            ports.append((p.device, ("OpenMV - " if is_omv else "") + desc, is_omv))
    except Exception:
        pass
    ports.sort(key=lambda t: not t[2])
    return [(d, desc) for d, desc, _ in ports] + [(SIMULATED, "no board needed, for testing")]


class CameraSession:
    """One connection to a camera, kept alive between page refreshes."""

    def __init__(self, port):
        self.port = port
        self.cam = None
        self.streaming = False
        self.info = {}
        self._t0 = time.time()
        self.lock = threading.Lock()

    @property
    def simulated(self):
        return self.port == SIMULATED

    def connect(self):
        if self.simulated:
            self.info = {"firmware": "simulated", "board": "simulated"}
            return
        from openmv import Camera
        self.cam = Camera(self.port)
        self.cam.connect()
        try:
            v = self.cam.version()
            fw = v.get("firmware_version")
            self.info["firmware"] = ".".join(map(str, fw)) if fw else "?"
        except Exception:
            self.info["firmware"] = "?"

    def disconnect(self):
        try:
            if self.cam:
                try:
                    self.cam.streaming(False)
                    self.cam.stop(timeout=2)
                except Exception:
                    pass
                self.cam.disconnect()
        finally:
            self.cam = None
            self.streaming = False

    def start_stream(self, color="rgb"):
        if self.simulated:
            self.streaming = True
            return
        pix = "GRAYSCALE" if color == "grayscale" else "RGB565"
        self.cam.exec(STREAM_SCRIPT.format(pixformat=pix))
        self.cam.streaming(True)
        self.streaming = True

    def run_script(self, script, stream=True):
        """Upload and run a MicroPython script on the board (it keeps running)."""
        if self.simulated:
            self.streaming = stream
            return
        self.cam.exec(script)
        self.cam.streaming(stream)
        self.streaming = stream

    def stop_script(self):
        if self.cam:
            self.cam.streaming(False)
            self.cam.stop(timeout=3)
        self.streaming = False

    def read_stdout(self):
        if self.simulated:
            return None
        return self.cam.read_stdout()

    def read_frame(self, timeout=2.0):
        """Latest frame as a PIL RGB image, or None."""
        if self.simulated:
            return self._fake_frame()
        with self.lock:
            return self._read_real(timeout)

    def _read_real(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            f = self.cam.read_frame()
            if f and f.get("data"):
                arr = np.frombuffer(f["data"], np.uint8)[: f["width"] * f["height"] * 3]
                return Image.fromarray(arr.reshape(f["height"], f["width"], 3), "RGB")
            time.sleep(0.02)
        return None

    def _fake_frame(self):
        """A moving coloured shape, so capture and preview can be tried without hardware."""
        t = time.time() - self._t0
        img = Image.new("RGB", (320, 240), (40 + int(20 * np.sin(t)), 60, 80))
        d = ImageDraw.Draw(img)
        x = 160 + int(80 * np.sin(t * 0.7))
        y = 120 + int(50 * np.cos(t * 0.9))
        shape = int(t / 4) % 3
        color = [(220, 60, 60), (60, 200, 80), (70, 110, 230)][shape]
        if shape == 0:
            d.ellipse((x - 40, y - 40, x + 40, y + 40), fill=color)
        elif shape == 1:
            d.rectangle((x - 40, y - 40, x + 40, y + 40), fill=color)
        else:
            d.polygon([(x, y - 45), (x - 45, y + 40), (x + 45, y + 40)], fill=color)
        d.text((6, 6), "SIMULATED", fill=(255, 255, 255))
        return img


# One camera connection for the whole app, so a page refresh (F5) does not leave the port open.
_ACTIVE = {"session": None}


def active():
    return _ACTIVE["session"]


def open_session(port):
    close_session()
    sess = CameraSession(port)
    sess.connect()
    _ACTIVE["session"] = sess
    return sess


def close_session():
    sess = _ACTIVE["session"]
    _ACTIVE["session"] = None
    if sess:
        sess.disconnect()
