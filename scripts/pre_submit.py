"""Audit this repository and an optional weight snapshot using the contestant pack."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BLOCKING_WARNINGS = {"import_unresolved", "hub_id_offline", "flash_attention_requested", "program_binds_loopback"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=os.environ.get("RC_PACK", ROOT.parent / "contestant-pack"))
    parser.add_argument("--weights", type=Path, help="local copy of the exact HF revision to submit")
    args = parser.parse_args()
    checks = args.pack / "checks" / "rc_checks"
    inventory = args.pack / "runtime" / "release.json"
    if not (checks / "rc_checks" / "__init__.py").is_file() or not inventory.is_file():
        parser.error("--pack must point to the contestant pack containing checks/rc_checks and runtime/release.json")
    if args.weights is not None and not args.weights.is_dir():
        parser.error("--weights must point to a local model snapshot directory")

    sys.path.insert(0, str(checks.resolve()))
    from rc_checks import check_repo, check_snapshot, load_release

    release = load_release(inventory)
    if not release.reserved_modules:
        parser.error(f"{inventory} does not list the judged image's supported imports")
    results = [check_repo(ROOT, release=release, weights_in_manifest_required=False)]
    if args.weights is not None:
        results.append(check_snapshot(args.weights, release=release))
    failed = False
    for result in results:
        failed |= not result.ok
        for finding in result.to_dict()["findings"]:
            print(f"{finding['severity']} {finding['code']} {finding['path'] or '-'}: {finding['message']}")
            failed |= finding["code"] in BLOCKING_WARNINGS
            if finding["code"] == "snapshot_format" and Path(finding["path"]).suffix.lower() == ".onnx":
                print("FAIL this PyTorch-only policy does not need ONNX exports; remove them from the next HF revision.")
                failed = True
    if failed:
        return 1
    print(f"PASS organizer static checks ({release.release_id}; manifest and judged-image import inventory)", flush=True)

    command = [sys.executable, str(ROOT / "scripts" / "selftest.py")]
    if args.weights is not None:
        command += ["--weights", str(args.weights.resolve())]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="")
    if args.weights is not None and result.returncode == 0 and "ALL PASS" not in result.stdout.splitlines():
        return 1
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
