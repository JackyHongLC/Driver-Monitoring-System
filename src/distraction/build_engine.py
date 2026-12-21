"""Check an ONNX transfer and optionally build a local TensorRT engine."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .deployment import PROFILES, sha256, verify
from .jetson import inspect_environment


def prepare(model, profile):
    spec = verify(model, profile)
    environment = inspect_environment()
    tool = environment["trtexec"]
    if not tool["flags"] or not all(tool["flags"].values()) or not tool["build_only_flag"]:
        raise ValueError("trtexec 缺少必要選項或無法執行。請先用 python3 -m src.distraction.jetson 檢查。")
    return {"source": spec, "environment": environment,
            "options": ["--fp16", tool["build_only_flag"]]}


def build(model, output, plan):
    # A new directory keeps old engines intact and preserves diagnostics on failure.
    output.mkdir(parents=True, exist_ok=False)
    log = output / "model.engine.log"
    binary = plan["environment"]["trtexec"]["binary"]
    with TemporaryDirectory(dir=output) as tmp:
        pending = Path(tmp) / "model.engine"
        command = [binary, f"--onnx={model.resolve()}", f"--saveEngine={pending.resolve()}",
                   *plan["options"]]
        with log.open("xb") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"trtexec 回傳 {result.returncode}，請查看 {log}")
        if not pending.is_file() or not pending.stat().st_size:
            raise ValueError(f"沒有產生非空的引擎檔，請查看 {log}")
        if verify(model, plan["source"]["profile"]) != plan["source"]:
            raise ValueError("建置期間來源模型或清單已變更，請重新核對")
        receipt = {**plan, "engine_sha256": sha256(pending),
                   "inference_verified": False, "layer_precision_verified": False}
        record = Path(tmp) / "model.engine.json"
        record.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.rename(output / "model.engine")
        record.rename(output / record.name)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Project ONNX file with matching .onnx.json")
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--build", type=Path, metavar="NEW_DIRECTORY",
                        help="Run trtexec and save a new engine. Omit to check only.")
    args = parser.parse_args()
    try:
        plan = prepare(args.model, args.profile)
        if args.build is None:
            result = {"action": "check_only", **plan}
        else:
            result = {"action": "engine_written", **build(args.model, args.build, plan)}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
