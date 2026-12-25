"""List and download single files from a huge .zip on a web server, WITHOUT downloading the whole zip.

A zip file ends with a table of contents. This tool reads only that table with HTTP "Range" requests,
then fetches just the files you pick. It needs a server that supports Range (most do). Standard library only.

    python remote_zip.py list URL --match "videos?/.*0(07|09)" --limit 50
    python remote_zip.py get  URL --match "annot.*behavior.*json" --dest D:\\ICBPS\\data\\pscs1            (plan only)
    python remote_zip.py get  URL --match "..." --dest D:\\ICBPS\\data\\pscs1 --go                         (download)

If the download needs a login, add  --user NAME  (the password is asked on screen and never stored)
or  --header "Cookie: ..."  /  --header "Authorization: ..."  copied from your own browser session.
"""
from __future__ import annotations

import argparse
import getpass
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

CHUNK = 8 * 1024 * 1024


class RemoteZipError(Exception):
    pass


@dataclass
class Entry:
    name: str
    method: int          # 0 stored, 8 deflate
    crc: int
    compressed: int
    size: int
    offset: int          # where the local header starts


class Remote:
    """HTTP Range reader."""

    def __init__(self, url: str, headers: dict[str, str] | None = None, retries: int = 3):
        self.url, self.headers, self.retries = url, headers or {}, retries
        self.total = self._probe()

    def _request(self, start: int, end: int):
        request = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={start}-{end}"})
        return urllib.request.urlopen(request, timeout=60)

    def _probe(self) -> int:
        try:
            with self._request(0, 0) as response:
                if response.status != 206:
                    raise RemoteZipError("The server ignored the Range request (status %s), so single files cannot be "
                                         "fetched from this link." % response.status)
                match = re.match(r"bytes \d+-\d+/(\d+)", response.headers.get("Content-Range", ""))
                if not match:
                    raise RemoteZipError("The server did not say how big the file is (no Content-Range).")
                response.read()
                return int(match.group(1))
        except urllib.error.HTTPError as err:
            raise RemoteZipError(f"The server refused the request: HTTP {err.code} {err.reason}") from err
        except urllib.error.URLError as err:
            raise RemoteZipError(f"Cannot reach the server: {err.reason}") from err

    def read(self, start: int, length: int) -> bytes:
        end = min(start + length, self.total) - 1
        if end < start:
            return b""
        last = None
        for attempt in range(self.retries):
            try:
                with self._request(start, end) as response:
                    if response.status != 206:
                        raise RemoteZipError("The server stopped honouring Range requests.")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise RemoteZipError("Short read from the server.")
                return data
            except (urllib.error.URLError, TimeoutError, ConnectionError, RemoteZipError) as err:
                last = err
                time.sleep(1.5 * (attempt + 1))
        raise RemoteZipError(f"Download failed after {self.retries} tries: {last}")


def read_directory(remote: Remote) -> list[Entry]:
    """Read the zip's table of contents (supports zip64)."""
    tail_size = min(remote.total, 65536 + 22 + 20 + 56)
    tail = remote.read(remote.total - tail_size, tail_size)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RemoteZipError("This does not look like a zip file (no end-of-archive record).")
    _, _, _, entries, total_entries, cd_size, cd_offset, _ = struct.unpack("<4s4H2LH", tail[pos:pos + 22])
    if 0xFFFF in (entries, total_entries) or 0xFFFFFFFF in (cd_size, cd_offset):
        locator = tail.rfind(b"PK\x06\x07", 0, pos)
        if locator < 0:
            raise RemoteZipError("zip64 archive without a zip64 locator.")
        eocd64_at = struct.unpack("<4sLQL", tail[locator:locator + 20])[2]
        record = remote.read(eocd64_at, 56)
        if record[:4] != b"PK\x06\x06":
            raise RemoteZipError("Bad zip64 end-of-archive record.")
        total_entries, cd_size, cd_offset = struct.unpack("<QQQ", record[32:56])
    directory = remote.read(cd_offset, cd_size)
    out, p = [], 0
    for _ in range(total_entries):
        if directory[p:p + 4] != b"PK\x01\x02":
            raise RemoteZipError("Damaged table of contents.")
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, offset) = struct.unpack(
            "<4s6H3L5H2L", directory[p:p + 46])[0:17]
        name_bytes = directory[p + 46: p + 46 + nlen]
        extra = directory[p + 46 + nlen: p + 46 + nlen + elen]
        name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        if 0xFFFFFFFF in (usize, csize, offset):  # real values are in the zip64 extra field
            q = 0
            while q + 4 <= len(extra):
                tag, size = struct.unpack("<HH", extra[q:q + 4])
                if tag == 1:
                    values = list(struct.unpack(f"<{size // 8}Q", extra[q + 4:q + 4 + size - size % 8]))
                    if usize == 0xFFFFFFFF and values:
                        usize = values.pop(0)
                    if csize == 0xFFFFFFFF and values:
                        csize = values.pop(0)
                    if offset == 0xFFFFFFFF and values:
                        offset = values.pop(0)
                    break
                q += 4 + size
        out.append(Entry(name, method, crc, csize, usize, offset))
        p += 46 + nlen + elen + clen
    return out


def safe_path(dest: Path, name: str) -> Path:
    """Map a zip entry name to a path inside `dest`; refuse anything that could escape it."""
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or PurePosixPath(name).is_absolute() or ".." in parts or ":" in parts[0]:
        raise RemoteZipError(f"Refusing unsafe name in the zip: {name!r}")
    return dest.joinpath(*parts)


def download(remote: Remote, entry: Entry, target: Path) -> None:
    """Fetch one entry, decompress it and check its CRC. Writes to a temporary name first."""
    if entry.method not in (0, 8):
        raise RemoteZipError(f"{entry.name}: unsupported compression method {entry.method}")
    header = remote.read(entry.offset, 30)
    if header[:4] != b"PK\x03\x04":
        raise RemoteZipError(f"{entry.name}: local header not found where the table of contents says")
    nlen, elen = struct.unpack("<HH", header[26:30])
    start = entry.offset + 30 + nlen + elen
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    crc, written = 0, 0
    inflater = zlib.decompressobj(-15) if entry.method == 8 else None
    with open(partial, "wb") as out:
        done = 0
        while done < entry.compressed:
            block = remote.read(start + done, min(CHUNK, entry.compressed - done))
            done += len(block)
            data = inflater.decompress(block) if inflater else block
            crc, written = zlib.crc32(data, crc), written + len(data)
            out.write(data)
        if inflater:
            data = inflater.flush()
            crc, written = zlib.crc32(data, crc), written + len(data)
            out.write(data)
    if written != entry.size or (crc & 0xFFFFFFFF) != entry.crc:
        partial.unlink(missing_ok=True)
        raise RemoteZipError(f"{entry.name}: size or checksum mismatch, file discarded")
    partial.replace(target)


def summarise(entries: list[Entry], depth: int) -> str:
    """One line per folder (first `depth` path parts): number of files, total size, extensions, one example."""
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        parts = PurePosixPath(e.name).parts
        key = "/".join(parts[:depth]) if len(parts) > depth else "/".join(parts[:-1]) or "(top level)"
        groups.setdefault(key, []).append(e)
    lines = []
    for key in sorted(groups):
        items = groups[key]
        extensions = sorted({PurePosixPath(e.name).suffix.lower() or "(none)" for e in items})
        lines.append(f"{len(items):6d} files {sum(e.size for e in items) / 1e9:8.2f} GB  {key}/  [{' '.join(extensions)}]"
                     f"  e.g. {PurePosixPath(items[0].name).name}")
    return "\n".join(lines)


def build_headers(args) -> dict[str, str]:
    headers = {"User-Agent": "remote-zip/1.0"}
    for item in args.header or []:
        key, _, value = item.partition(":")
        headers[key.strip()] = value.strip()
    if args.user:
        password = getpass.getpass(f"Password for {args.user}: ")
        headers["Authorization"] = "Basic " + b64encode(f"{args.user}:{password}".encode()).decode()
    return headers


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "get"])
    parser.add_argument("url")
    parser.add_argument("--match", help="regular expression for the entry names (case-insensitive)")
    parser.add_argument("--limit", type=int, default=100, help="list: most entries to print")
    parser.add_argument("--summary", type=int, metavar="DEPTH", help="list: instead of names, show the folders down to DEPTH levels with file counts, sizes and example names")
    parser.add_argument("--dest", type=Path, help="get: folder to save into")
    parser.add_argument("--go", action="store_true", help="get: really download (otherwise only show the plan)")
    parser.add_argument("--max-gb", type=float, default=4.0, help="get: refuse to download more than this")
    parser.add_argument("--header", action="append", help='extra header, e.g. "Cookie: a=b"')
    parser.add_argument("--user", help="user name for basic authentication")
    args = parser.parse_args(argv)

    try:
        remote = Remote(args.url, build_headers(args))
        entries = [e for e in read_directory(remote) if not e.name.endswith("/")]
        if args.match:
            pattern = re.compile(args.match, re.I)
            entries = [e for e in entries if pattern.search(e.name)]
        print(f"zip size {remote.total / 1e9:.2f} GB; {len(entries)} matching files")
        if args.command == "list" and args.summary:
            print(summarise(entries, args.summary))
            return 0
        if args.command == "list":
            for e in entries[:args.limit]:
                print(f"{e.size / 1e6:10.1f} MB  {'stored ' if e.method == 0 else 'deflate'}  {e.name}")
            if len(entries) > args.limit:
                print(f"... {len(entries) - args.limit} more (raise --limit or narrow --match)")
            return 0
        if not args.dest or not args.match:
            raise RemoteZipError("get needs both --match and --dest")
        total = sum(e.size for e in entries)
        print(f"plan: {len(entries)} files, {total / 1e9:.2f} GB to save under {args.dest}")
        for e in entries[:20]:
            print(f"  {e.size / 1e6:9.1f} MB  {e.name}")
        if total > args.max_gb * 1e9:
            raise RemoteZipError(f"more than --max-gb {args.max_gb} GB; narrow --match or raise the limit")
        args.dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(args.dest).free
        if total + 1.5e9 > free:
            raise RemoteZipError(f"not enough free space: need {total / 1e9:.2f} GB + 1.5 GB spare, have {free / 1e9:.2f} GB")
        if not args.go:
            print("nothing downloaded (add --go to download)")
            return 0
        for i, e in enumerate(entries, 1):
            target = safe_path(args.dest, e.name)
            print(f"[{i}/{len(entries)}] {e.name} ({e.size / 1e6:.1f} MB)", flush=True)
            download(remote, e, target)
        print("done")
        return 0
    except RemoteZipError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
