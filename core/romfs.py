"""
Write models into the board's ROMFS without OpenMV IDE, using mpremote (pip install mpremote).

A deploy replaces the whole ROMFS image, so we:
  1. list and copy the files already in /rom to the PC (also kept as a backup),
  2. build a new image with them + the new files, every file aligned to 64 bytes
     (TFLite models run straight from flash and need aligned data; mpremote's own builder does not align),
  3. write it with `mpremote romfs deploy <image>` and check /rom afterwards.
Format: MicroPython VfsRom (extmod/vfs_rom.c), the same one OpenMV IDE writes.
"""
import os
import shutil
import time

from .project import ROOT

HEADER = b"\xd2\xcd\x31"
KIND_PADDING, KIND_DATA_VERBATIM, KIND_DIRECTORY, KIND_FILE = 1, 2, 4, 5
ALIGN = 64
BACKUP_DIR = os.path.join(ROOT, ".romfs_backup")


# ---------------------------------------------------------------- image format
def _uint(v):
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.insert(0, 0x80 | (v & 0x7F))
        v >>= 7
    return bytes(out)


def _uint_fixed(v, width):
    """Same value, padded with 0x80 bytes to a fixed width (valid in this format)."""
    e = _uint(v)
    return b"\x80" * (width - len(e)) + e


def _rec(kind, payload):
    return _uint(kind) + _uint(len(payload)) + payload


def _padding(n):
    """A padding record that is exactly n bytes long (n == 0 or n >= 2)."""
    if n == 0:
        return b""
    for zeros in range(n - 1, -1, -1):
        r = _uint(KIND_PADDING) + _uint(zeros) + bytes(zeros)
        if len(r) == n:
            return r
    raise ValueError(n)


def build_image(files, align=ALIGN):
    """files: [(name, bytes)] for the root folder. Returns the ROMFS image (bytes), file data aligned."""
    LEN_WIDTH = 4                                    # size field written with a fixed width (max 256 MB)
    body = bytearray()
    start = len(HEADER) + LEN_WIDTH
    for name, data in files:
        nm = name.encode("ascii")
        inner = _uint(len(nm)) + nm
        data_hdr = _uint(KIND_DATA_VERBATIM) + _uint(len(data))
        payload_len = len(inner) + len(data_hdr) + len(data)
        file_hdr = _uint(KIND_FILE) + _uint(payload_len)
        # offset where this file's bytes will start if no padding is added
        data_off = start + len(body) + len(file_hdr) + len(inner) + len(data_hdr)
        pad = (-data_off) % align
        if pad == 1:
            pad += align
        body += _padding(pad)
        body += file_hdr + inner + data_hdr + data
    return HEADER + _uint_fixed(len(body), LEN_WIDTH) + bytes(body)


def parse_image(img):
    """[(name, data_offset, data)] for the files in the root of a ROMFS image (used to check our images)."""
    assert img[:3] == HEADER, "not a ROMFS image"

    def read_uint(buf, i):
        v = 0
        while True:
            b = buf[i]
            i += 1
            v = (v << 7) | (b & 0x7F)
            if not b & 0x80:
                return v, i

    size, i = read_uint(img, 3)
    end, out = i + size, []
    while i < end:
        kind, i = read_uint(img, i)
        ln, i = read_uint(img, i)
        if kind == KIND_FILE:
            j = i
            nl, j = read_uint(img, j)
            name = img[j:j + nl].decode()
            j += nl
            while j < i + ln:
                k, j = read_uint(img, j)
                l2, j = read_uint(img, j)
                if k == KIND_DATA_VERBATIM:
                    out.append((name, j, bytes(img[j:j + l2])))
                j += l2
        i += ln
    return out


# ---------------------------------------------------------------- talking to the board
class Board:
    """Raw-REPL connection through mpremote's serial transport, with our own timeouts and fast transfers."""

    def __init__(self, port):
        try:
            from mpremote.transport_serial import SerialTransport
        except ImportError:
            raise RuntimeError("mpremote is not installed in the app's environment: pip install mpremote")
        try:
            self.t = SerialTransport(port, baudrate=115200)
        except Exception as e:
            raise RuntimeError(f"Could not open {port}: {e}. Close OpenMV IDE and disconnect the board in the app "
                               "first (only one program can use the port).")
        self.port = port
        self.t.enter_raw_repl(soft_reset=True)        # a soft reset also re-mounts /rom from what is in flash

    def run(self, code, timeout=30):
        out, err = self.t.exec_raw(code, timeout=timeout)
        if err:
            raise RuntimeError("Board error: " + err.decode(errors="replace").strip().splitlines()[-1])
        return out.decode(errors="replace")

    def reset(self):
        """Soft reset (the firmware mounts /rom again), then back to the raw REPL."""
        self.t.exit_raw_repl()
        self.t.enter_raw_repl(soft_reset=True)

    def close(self):
        try:
            self.t.exit_raw_repl()
        except Exception:
            pass
        try:
            self.t.close()
        except Exception:
            pass


LIST_CODE = """import os
try:
 import hashlib, binascii
 H=1
except ImportError:
 H=0
r=[]
try:
 names=os.listdir('/rom')
except OSError:
 names=[]
for n in names:
 p='/rom/'+n
 s=os.stat(p)[6]
 h=''
 if H:
  m=hashlib.sha256()
  f=open(p,'rb')
  while True:
   b=f.read(8192)
   if not b:
    break
   m.update(b)
  f.close()
  h=binascii.hexlify(m.digest()).decode()
 r.append((n,s,h))
print('ROM='+repr(r))
"""

PART_CODE = """import vfs
d=vfs.rom_ioctl(2,0)
print('PART=%d,%d'%(len(d) if not isinstance(d,int) else -1, vfs.rom_ioctl(6,0)))
"""

READ_CODE = """import binascii
f=open('/rom/{name}','rb')
while True:
 b=f.read(12288)
 if not b:
  break
 print(binascii.b2a_base64(b).decode().strip())
f.close()
print('END')
"""

ERASE_CODE = """import vfs
try:
 vfs.umount('/rom')
except Exception:
 pass
print('MIN=%d'%vfs.rom_ioctl(3,0,{length}))
"""

WRITE_CODE = "import vfs,binascii\nprint('W=%d'%vfs.rom_ioctl(4,0,{offset},binascii.a2b_base64({data!r})))\n"
FINISH_CODE = "import vfs\nprint('F=%d'%vfs.rom_ioctl(5,0))\n"


def _sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def check_available():
    try:
        import mpremote  # noqa: F401
        return True
    except ImportError:
        return False


def _value(out, key):
    for line in out.splitlines():
        if line.startswith(key):
            return line[len(key):]
    raise RuntimeError(f"Unexpected answer from the board: {out.strip()[:200]}")


def board_partition(b):
    size, block = (int(v) for v in _value(b.run(PART_CODE), "PART=").split(","))
    if size <= 0:
        raise RuntimeError("This board has no ROMFS partition.")
    return size


def board_list(b):
    import ast
    return [tuple(x) for x in ast.literal_eval(_value(b.run(LIST_CODE, timeout=120), "ROM="))]


def board_read(b, name):
    import binascii
    out = b.run(READ_CODE.format(name=name), timeout=60)
    lines = out.strip().splitlines()
    if not lines or lines[-1].strip() != "END":
        raise RuntimeError(f"Incomplete read of {name}")
    return b"".join(binascii.a2b_base64(l) for l in lines[:-1] if l.strip())


def board_write_image(b, img, say=print):
    import binascii
    say(f"Erasing {len(img) / 1e6:.2f} MB of ROMFS flash (can take a minute or two)...")
    t0 = time.time()
    min_write = int(_value(b.run(ERASE_CODE.format(length=len(img)), timeout=600), "MIN="))
    if min_write < 0:
        raise RuntimeError(f"Erase failed (error {min_write}).")
    say(f"  erased in {time.time() - t0:.0f} s")
    chunk = 16384
    if min_write > 0 and chunk % min_write:
        chunk = (chunk // min_write + 1) * min_write
    t0, last = time.time(), 0.0
    for off in range(0, len(img), chunk):
        part = img[off:off + chunk]
        if min_write > 0 and len(part) % min_write:
            part += b"\xff" * (min_write - len(part) % min_write)
        r = int(_value(b.run(WRITE_CODE.format(offset=off, data=binascii.b2a_base64(part).strip()), timeout=60), "W="))
        if r < 0:
            raise RuntimeError(f"Write failed at offset {off} (error {r}).")
        if time.time() - last > 5:
            last = time.time()
            say(f"  written {min(len(img), off + chunk) / 1e6:.2f} / {len(img) / 1e6:.2f} MB")
    say(f"  written in {time.time() - t0:.0f} s")
    try:                                  # optional step: some firmwares answer -22 (not implemented); mpremote
        r = int(_value(b.run(FINISH_CODE), "F="))   # ignores it too. The hash check after the reset decides.
        if r < 0:
            say(f"  (note: the board answered {r} to the optional 'finish write' step; checking the files instead)")
    except Exception as e:
        say(f"  (note: 'finish write' step not available: {e}; checking the files instead)")


def _cached(name, size, sha):
    """A file already in a backup folder with the same size and hash (so it need not be read again)."""
    if not sha or not os.path.isdir(BACKUP_DIR):
        return None
    for d in sorted(os.listdir(BACKUP_DIR), reverse=True):
        p = os.path.join(BACKUP_DIR, d, name)
        if os.path.isfile(p) and os.path.getsize(p) == size and _sha(open(p, "rb").read()) == sha:
            return p
    return None


def list_rom(port):
    """[(name, size)] of the files in /rom (used by the page)."""
    b = Board(port)
    try:
        return [(n, s) for n, s, _ in board_list(b)]
    finally:
        b.close()


def partition(port):
    b = Board(port)
    try:
        return board_partition(b)
    finally:
        b.close()


def read_info(port):
    """(files [(name, size)], partition size) in one connection."""
    b = Board(port)
    try:
        return [(n, s) for n, s, _ in board_list(b)], board_partition(b)
    finally:
        b.close()


def send(port, new_files, keep=None, say=print):
    """
    Put new_files {name: local_path} into ROMFS, keeping the files in `keep` (None = all except replaced ones).
    The current files are saved to a backup folder first (files already backed up are not read again).
    """
    b = Board(port)
    try:
        say("Reading the board's ROMFS...")
        size = board_partition(b)
        before = board_list(b)
        names_before = [n for n, _, _ in before]
        keep = [n for n in (names_before if keep is None else keep) if n in names_before and n not in new_files]
        total = sum(sz for n, sz, _ in before if n in keep) + sum(os.path.getsize(p) for p in new_files.values())
        if total + 64 * (len(keep) + len(new_files)) + 1024 > size:
            raise RuntimeError(f"Does not fit: {total / 1e6:.2f} MB of files for a {size / 1e6:.2f} MB ROMFS. "
                               "Untick some of the board's current files.")

        new_sha = {nm: _sha(open(pth, "rb").read()) for nm, pth in new_files.items()}
        on_board = {nm: sha for nm, _, sha in before}
        if (set(keep) == set(names_before) - set(new_files)
                and all(on_board.get(nm) == h and h for nm, h in new_sha.items())):
            say("The board already has exactly this file (same hash): nothing to write.")
            return dict(before=[(nm, sz) for nm, sz, _ in before], after=[(nm, sz) for nm, sz, _ in before],
                        image_bytes=0, backup=None, unchanged=True)

        backup = os.path.join(BACKUP_DIR, time.strftime("%Y%m%d_%H%M%S"))
        n = 1
        while os.path.exists(backup):
            backup = os.path.join(BACKUP_DIR, time.strftime("%Y%m%d_%H%M%S") + f"_{n}")
            n += 1
        os.makedirs(backup)
        # Only the files we keep are needed (the board sends data slowly, ~10 KB/s): files being replaced or
        # unticked are not copied back; files already in a backup with the same hash are not read again.
        t0, read_bytes = time.time(), 0
        for name, sz, sha in before:
            if name not in keep:
                continue
            dst = os.path.join(backup, name)
            src = _cached(name, sz, sha)
            if src:
                shutil.copy(src, dst)
                continue
            say(f"  reading {name} ({sz / 1e6:.2f} MB) from the board (about {sz / 10e3 / 60:.0f} min)...")
            data = board_read(b, name)
            if len(data) != sz or (sha and _sha(data) != sha):
                raise RuntimeError(f"Copy of {name} from the board is incomplete; nothing was written.")
            open(dst, "wb").write(data)
            read_bytes += sz
        dropped = [nm for nm in names_before if nm not in keep and nm not in new_files]
        say(f"Kept files saved in {backup} ({read_bytes / 1e6:.2f} MB read from the board in "
            f"{time.time() - t0:.0f} s, the rest was already backed up)"
            + (f"; removed without copying: {', '.join(dropped)}" if dropped else ""))

        files = [(nm, open(os.path.join(backup, nm), "rb").read()) for nm in names_before if nm in keep]
        files += [(nm, open(p, "rb").read()) for nm, p in new_files.items()]
        img = build_image(files)
        check = {nm: (off, d) for nm, off, d in parse_image(img)}
        if not keep and not os.listdir(backup):
            os.rmdir(backup)                                  # nothing kept: no empty backup folder
            backup = None
        for nm, d in files:                                   # self-check before touching the board
            if nm not in check or check[nm][1] != d or check[nm][0] % ALIGN:
                raise RuntimeError(f"Internal check of the new ROMFS image failed for {nm}; nothing was written.")
        say(f"Writing a {len(img) / 1e6:.2f} MB ROMFS image ({len(files)} files)... do not unplug the board.")
        board_write_image(b, img, say)
        b.reset()
        after = board_list(b)
        got = {nm: sha for nm, _, sha in after}
        bad = [nm for nm, d in files if nm not in got or (got[nm] and got[nm] != _sha(d))]
        if bad:
            raise RuntimeError(f"After writing, these files are missing or different on the board: {bad}. "
                               f"Your previous files are in {backup}: use 'Put back an earlier ROMFS'.")
        say("ROMFS now: " + ", ".join(f"{nm} ({sz / 1e6:.2f} MB)" for nm, sz, _ in after) + "  (all checked)")
        return dict(before=[(nm, sz) for nm, sz, _ in before], after=[(nm, sz) for nm, sz, _ in after],
                    image_bytes=len(img), backup=backup)
    finally:
        b.close()


def backups():
    if not os.path.isdir(BACKUP_DIR):
        return []
    return sorted((d for d in os.listdir(BACKUP_DIR) if os.path.isdir(os.path.join(BACKUP_DIR, d))), reverse=True)


def restore(port, backup_name, say=print):
    """Write a backup folder back as the whole ROMFS."""
    folder = os.path.join(BACKUP_DIR, backup_name)
    files = {nm: os.path.join(folder, nm) for nm in sorted(os.listdir(folder))}
    return send(port, files, keep=[], say=say)
