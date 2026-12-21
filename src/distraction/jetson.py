"""Inspect local Jetson and trtexec information without building or running a model."""
import argparse
import json
import platform
from pathlib import Path
import re
import shutil
import subprocess


NANO_MODULES = {"p3767-0003", "p3767-0004", "p3767-0005"}
BUILD_FLAGS = ("--onnx", "--saveEngine", "--fp16")


def read_text(path):
    try:
        return path.read_bytes().decode("utf-8", errors="replace").rstrip("\0\n ")
    except OSError:
        return ""


def package_versions():
    # dpkg-query may return nonzero when only some requested packages are installed.
    if not shutil.which("dpkg-query"):
        return {}
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Package}\\t${Status}\\t${Version}\\n",
             "nvidia-jetpack", "nvidia-l4t-core", "libnvinfer-bin", "libnvinfer[0-9]*", "cuda-cudart-*"],
            capture_output=True, text=True, errors="replace", timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    packages = {}
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[1].endswith(" ok installed") and fields[2]:
            packages[fields[0]] = fields[2]
    return packages


def inspect_trtexec():
    binary = shutil.which("trtexec") or shutil.which("/usr/src/tensorrt/bin/trtexec")
    if not binary:
        return {"status": "not_found", "flags": None}
    try:
        result = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=15)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "flags": None}
    except OSError:
        return {"status": "cannot_start", "flags": None}
    if result.returncode:
        return {"status": "help_failed", "exit_code": result.returncode, "flags": None}
    # Only count option definitions. A removed option can still be mentioned in prose.
    options = re.findall(r"^\s*(--[\w-]+)(?=[=\s]|$)", result.stdout, re.MULTILINE)
    version = re.search(r"\[TensorRT (v[\d.]+)\]", result.stdout)
    build_only = next((flag for flag in ("--skipInference", "--buildOnly") if flag in options), None)
    return {"status": "help_read", "binary": binary, "build_only_flag": build_only,
            "banner_version": version.group(1) if version else None,
            "flags": {flag: flag in options for flag in BUILD_FLAGS}}


def inspect_environment():
    system, machine = platform.system(), platform.machine()
    model = read_text(Path("/proc/device-tree/model"))
    compatible = read_text(Path("/proc/device-tree/compatible"))
    modules = sorted(set(re.findall(r"p3767-\d{4}(?!\d)", compatible.lower())))
    release = read_text(Path("/etc/nv_tegra_release")).splitlines()
    packages = package_versions()
    tool = inspect_trtexec()
    review = []
    if system != "Linux" or machine.lower() not in ("aarch64", "arm64"):
        review.append("請在目標板的 ARM64 Linux 環境執行。")
    if len(modules) != 1 or modules[0] not in NANO_MODULES:
        review.append("裝置樹未能唯一對應 Orin Nano 模組，請核對實際模組編號。")
    if not (release and re.search(r"\bR\d+\b", release[0])) and "nvidia-l4t-core" not in packages:
        review.append("未取得 Jetson Linux 版本，請核對板端或容器環境。")
    if tool["flags"] is None:
        review.append("無法讀取 trtexec --help，請檢查工具位置與執行環境。")
    else:
        missing = [flag for flag, present in tool["flags"].items() if not present]
        if missing:
            review.append("目前建置方式需要的選項未列出，請核對 TensorRT 版本與用法，包括 " + ", ".join(missing))
        if not tool["build_only_flag"]:
            review.append("找不到只建置引擎的 --skipInference 或 --buildOnly 選項。")
    return {
        "system": system, "machine": machine, "python": platform.python_version(),
        "device_tree_model": model or None, "module_ids": modules,
        "l4t_release": release[0] if release else None, "packages": packages,
        "trtexec": tool, "review": review,
        "engine_built_by_check": False, "inference_tested_by_check": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Also save a new local JSON file")
    args = parser.parse_args()
    data = inspect_environment()
    report = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(report)
        except OSError as error:
            parser.error(str(error))
    print(report, end="")
    return 1 if data["review"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
