"""Break the key logic on purpose, confirm the tests fail, restore the file, confirm they pass again."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT.parent / "evidence" / "M8_mutation_checks.txt"
MUTATIONS = [
    ("(a) future target looks at the CURRENT step instead of h steps ahead", "m8_convlstm/data.py",
     "        ahead = ends + h\n", "        ahead = ends + 0\n"),
    ("(b) panic_only scheme maps panic to Safe", "m8_convlstm/labels.py",
     '"panic_only": {5: SAFE, 3: SAFE, 4: SAFE, 1: DANGEROUS},', '"panic_only": {5: SAFE, 3: SAFE, 4: SAFE, 1: SAFE},'),
    ("(c) onset needs no quiet stretch before it", "m8_convlstm/metrics.py",
     "            if below >= quiet_steps:", "            if below >= 0:"),
]


def run() -> tuple[int, list[str]]:
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line"], cwd=ROOT,
                       capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("FAILED") or " passed" in l or " failed" in l]
    return p.returncode, lines


out = ["M8 mutation checks: break the code on purpose, confirm tests fail, restore, confirm they pass.", ""]
bad = False
for name, rel, old, new in MUTATIONS:
    target = ROOT / rel
    original = target.read_bytes()
    text = original.decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    assert text.count(old) == 1, f"pattern not found exactly once: {name}"
    try:
        target.write_bytes(text.replace(old, new).encode("utf-8"))
        code, lines = run()
    finally:
        target.write_bytes(original)
    restored = hashlib.sha256(target.read_bytes()).hexdigest() == hashlib.sha256(original).hexdigest()
    code2, lines2 = run()
    bad |= code == 0 or code2 != 0 or not restored
    out += [f"=== MUTATION {name} ===", f"file: {rel}", f"pytest exit code: {code} "
            f"({'tests FAILED, as required' if code else 'NOT CAUGHT'})", *lines,
            f"--- restored (identical to original: {restored}) ---", f"pytest exit code: {code2}", *lines2, ""]
LOG.write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
print("OVERALL:", "PROBLEM" if bad else "all mutations caught and restored")
