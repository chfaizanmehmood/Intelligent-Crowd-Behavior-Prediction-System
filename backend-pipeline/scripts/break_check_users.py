"""Break one rule at a time and confirm a test fails (the file is always restored). Writes the evidence file."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
A, D, L = (ROOT / "icbps_pipeline" / n for n in ("accounts_api.py", "db.py", "live.py"))
USERS = "tests/test_users_api.py"
CASES = [
    ("sign-up is active without approval", A, 'role="operator", active=False,', 'role="operator", active=True,', USERS),
    ("role choice is not checked", A, "body.role is not None and body.role != user.role", "False", USERS),
    ("disabled users keep their session", A, "row is None or not row.active", "row is None", USERS),
    ("role is read from the old token", A, 'claims["role"] = row.role', "pass", USERS),
    ("operators may change users", A, '("PATCH", re.compile(r"^/api/users")),', "", USERS),
    ("operators may remove users", A, ',\n              ("DELETE", re.compile(r"^/api/users"))]', "]", USERS),
    ("current password is not checked", A, "if not check_password(body.current, user.password_hash):", "if False:", USERS),
    ("an admin can remove their own account", A, '"own_account", "you cannot remove', '"x", "you cannot remove', USERS),
    ("results are doubled on a second run", D, "db.execute(delete(table).where(table.video_id == video_id))", "pass", USERS),
    ("YOLO runs twice", L, "lambda: ReplayDetector(self.detector, detections)", "lambda: self.detector", "tests/test_live_api.py"),
]
lines, survivors = [], 0
for name, path, old, new, tests in CASES:
    original = path.read_bytes()
    text = original.decode("utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, (name, text.count(old))
    try:
        path.write_text(text.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", tests, "-q", "-x", "--no-header", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    finally:
        path.write_bytes(original)
    failed = next((l for l in r.stdout.splitlines() if l.startswith("FAILED")), "")[:110]
    survivors += r.returncode == 0
    lines.append(f"{'NOT CAUGHT' if r.returncode == 0 else 'caught    '} | {name} | {failed}")
    print(lines[-1], flush=True)
(ROOT.parent / "evidence" / "Users_api_break_checks.txt").write_text("\n".join(lines) + f"\n{len(CASES) - survivors} of {len(CASES)} deliberate faults caught\n", encoding="utf-8")
