"""Read single members of a remote zip over HTTP byte ranges (explicit start-end ranges only;
some hosts, e.g. GitHub release assets, reject suffix ranges). Used to take a few files from
large per-speaker archives without downloading them."""

from __future__ import annotations

import io
import subprocess
import zipfile


class RangeFile(io.RawIOBase):
    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        out = subprocess.run(["curl", "-sIL", "--max-time", "60", url], capture_output=True, text=True).stdout
        sizes = [int(l.split(":")[1]) for l in out.lower().splitlines() if l.startswith("content-length")]
        self.size = sizes[-1]

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, start, end):
        r = subprocess.run(["curl", "-sL", "--max-time", "600", "-r", f"{start}-{end}", self.url], capture_output=True)
        if r.returncode != 0:
            raise OSError(f"range fetch failed: {r.returncode}")
        return r.stdout

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self._get(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 16))
