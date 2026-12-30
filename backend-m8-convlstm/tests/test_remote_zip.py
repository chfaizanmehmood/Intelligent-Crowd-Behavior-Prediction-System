"""remote_zip.py against a LOCAL fake server that supports HTTP Range. All data here is SYNTHETIC."""
import functools
import http.server
import io
import os
import re
import sys
import threading
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import remote_zip as rz  # noqa: E402


class RangeHandler(http.server.BaseHTTPRequestHandler):
    root: Path
    support_range = True
    seen_ranges: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        data = (self.root / self.path.lstrip("/")).read_bytes()
        header = self.headers.get("Range")
        if header and self.support_range:
            start, end = re.match(r"bytes=(\d+)-(\d+)", header).groups()
            start, end = int(start), min(int(end), len(data) - 1)
            type(self).seen_ranges.append((start, end))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            body = data[start:end + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(tmp_path):
    video = os.urandom(300_000)                       # incompressible, stored
    report = (b"frame,label\n" + b"12,walking\n" * 5000)  # compresses well, deflated
    big = os.urandom(50_000)
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as z:
        z.writestr(zipfile.ZipInfo("videos/video_007.mp4"), video, zipfile.ZIP_STORED)
        z.writestr(zipfile.ZipInfo("videos/video_009.mp4"), video[::-1], zipfile.ZIP_STORED)
        z.writestr(zipfile.ZipInfo("labels/behaviour.json"), report, zipfile.ZIP_DEFLATED)
        info = zipfile.ZipInfo("zip64/forced.bin")
        with z.open(info, "w", force_zip64=True) as handle:
            handle.write(big)
        z.writestr(zipfile.ZipInfo("../evil.txt"), b"x", zipfile.ZIP_STORED)
        z.writestr(zipfile.ZipInfo("empty_dir/"), b"")
    RangeHandler.root, RangeHandler.support_range, RangeHandler.seen_ranges = tmp_path, True, []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{httpd.server_port}/data.zip", "video": video, "report": report, "big": big,
           "size": (tmp_path / "data.zip").stat().st_size}
    httpd.shutdown()


def test_directory_is_read_without_the_whole_file(server):
    remote = rz.Remote(server["url"])
    names = {e.name: e for e in rz.read_directory(remote)}
    assert set(names) == {"videos/video_007.mp4", "videos/video_009.mp4", "labels/behaviour.json", "zip64/forced.bin",
                          "../evil.txt", "empty_dir/"}
    assert names["videos/video_007.mp4"].size == 300_000 and names["videos/video_007.mp4"].method == 0
    assert names["labels/behaviour.json"].method == 8 and names["labels/behaviour.json"].compressed < 5000
    assert names["zip64/forced.bin"].size == 50_000
    fetched = sum(end - start + 1 for start, end in RangeHandler.seen_ranges)
    assert fetched < server["size"] / 2        # only the tail and the directory were read


def test_download_gives_identical_bytes_and_skips_other_files(server, tmp_path):
    remote = rz.Remote(server["url"])
    entries = {e.name: e for e in rz.read_directory(remote)}
    RangeHandler.seen_ranges.clear()
    out = tmp_path / "out"
    for name, expected in (("videos/video_007.mp4", server["video"]), ("labels/behaviour.json", server["report"]),
                           ("zip64/forced.bin", server["big"])):
        rz.download(remote, entries[name], rz.safe_path(out, name))
        assert rz.safe_path(out, name).read_bytes() == expected
    assert not list(out.rglob("*.part"))
    assert not (out / "videos" / "video_009.mp4").exists()
    assert sum(end - start + 1 for start, end in RangeHandler.seen_ranges) < 450_000 + 50_000 + 10_000 + 200


def test_corrupted_download_is_rejected_and_not_kept(server, tmp_path):
    remote = rz.Remote(server["url"])
    entry = next(e for e in rz.read_directory(remote) if e.name == "videos/video_007.mp4")
    entry.crc ^= 1
    with pytest.raises(rz.RemoteZipError, match="checksum"):
        rz.download(remote, entry, tmp_path / "x.mp4")
    assert not (tmp_path / "x.mp4").exists() and not (tmp_path / "x.mp4.part").exists()


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/path.txt", "a/../../b.txt", "C:/windows/x.txt"])
def test_unsafe_names_are_refused(tmp_path, name):
    with pytest.raises(rz.RemoteZipError, match="unsafe"):
        rz.safe_path(tmp_path, name)


def test_safe_names_stay_inside_the_folder(tmp_path):
    assert rz.safe_path(tmp_path, "videos/a b.mp4") == tmp_path / "videos" / "a b.mp4"


def test_server_without_range_support_gives_a_clear_error(server):
    RangeHandler.support_range = False
    with pytest.raises(rz.RemoteZipError, match="ignored the Range"):
        rz.Remote(server["url"])


def test_not_a_zip_and_unreachable_server(tmp_path, server):
    (tmp_path / "plain.txt").write_bytes(b"hello" * 100)
    base = server["url"].rsplit("/", 1)[0]
    with pytest.raises(rz.RemoteZipError, match="does not look like a zip"):
        rz.read_directory(rz.Remote(base + "/plain.txt"))
    with pytest.raises(rz.RemoteZipError, match="Cannot reach|refused"):
        rz.Remote("http://127.0.0.1:9/none.zip")


def test_command_line_plan_does_not_download_unless_asked(server, tmp_path, capsys):
    out = tmp_path / "dl"
    assert rz.main(["get", server["url"], "--match", r"video_007", "--dest", str(out)]) == 0
    assert "nothing downloaded" in capsys.readouterr().out and not list(out.rglob("*.mp4"))
    assert rz.main(["get", server["url"], "--match", r"video_007", "--dest", str(out), "--go"]) == 0
    assert (out / "videos" / "video_007.mp4").read_bytes() == server["video"]


def test_command_line_refuses_too_big_a_plan_and_unsafe_entries(server, tmp_path, capsys):
    assert rz.main(["get", server["url"], "--match", r"video_", "--dest", str(tmp_path / "d"), "--max-gb", "0.0001"]) == 1
    assert "max-gb" in capsys.readouterr().err
    assert rz.main(["get", server["url"], "--match", r"evil", "--dest", str(tmp_path / "e"), "--go"]) == 1
    assert "unsafe" in capsys.readouterr().err and not (tmp_path / "evil.txt").exists()


def test_list_filters_by_name(server, capsys):
    assert rz.main(["list", server["url"], "--match", r"\.mp4$"]) == 0
    out = capsys.readouterr().out
    assert "video_007.mp4" in out and "behaviour.json" not in out and "2 matching files" in out


def test_summary_groups_files_by_folder(server, capsys):
    assert rz.main(["list", server["url"], "--summary", "1"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"2 files\s+0\.00 GB\s+videos/\s+\[\.mp4\]", out)
    assert re.search(r"1 files .* labels/ .*\.json", out) and "zip64/" in out
    lines = rz.summarise([rz.Entry("a/b/c.txt", 0, 0, 1, 10, 0), rz.Entry("a/d.txt", 0, 0, 1, 20, 0),
                          rz.Entry("top.txt", 0, 0, 1, 5, 0)], 2)
    assert "(top level)" in lines and "a/b/" in lines and "a/" in lines
