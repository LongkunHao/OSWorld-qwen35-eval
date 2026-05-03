from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs"
LOG_PATH = LOG_DIR / "qwen35_watchdog.log"
EVAL_STDOUT_PATH = LOG_DIR / "qwen35_watchdog_eval_stdout.log"
SSH_STDOUT_PATH = LOG_DIR / "qwen35_watchdog_ssh.log"

RESULT_DIR = "./results/qwen35-base_20260503"
RESULT_ROOT = ROOT / "results/qwen35-base_20260503/pyautogui/screenshot/qwen35-base"
TEST_META = ROOT / "evaluation_examples/test_nogdrive.json"
KEY_SRC = Path("/mnt/c/Users/32026/.ssh/id_ed25519")
KEY_DST = Path.home() / ".ssh/id_ed25519_evoweb"

SSH_CMD = [
    "ssh",
    "-N",
    "-o",
    "ExitOnForwardFailure=yes",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=3",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-L",
    "18011:127.0.0.1:8011",
    "-p",
    "31346",
    "-i",
    str(KEY_DST),
    "root@47.79.124.13",
]

EVAL_CMD = [
    "conda",
    "run",
    "--no-capture-output",
    "-n",
    "osworld",
    "python",
    "scripts/python/run_multienv_qwen35vl.py",
    "--provider_name",
    "docker",
    "--headless",
    "--observation_type",
    "screenshot",
    "--model",
    "qwen35-base",
    "--base_url",
    "http://127.0.0.1:18011/v1",
    "--api_key",
    "dummy",
    "--sleep_after_execution",
    "3",
    "--max_steps",
    "15",
    "--num_envs",
    "2",
    "--client_password",
    "password",
    "--image_max",
    "16",
    "--max_tokens",
    "8192",
    "--result_dir",
    RESULT_DIR,
    "--log_level",
    "INFO",
]


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as file_obj:
        file_obj.write(line + "\n")


def command_lines() -> list[tuple[int, str]]:
    proc = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    lines: list[tuple[int, str]] = []
    for raw_line in proc.stdout.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        pid_text, _, args = raw_line.partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        lines.append((pid, args))
    return lines


def find_pids(needle: str) -> list[int]:
    return [pid for pid, args in command_lines() if needle in args and "watch_qwen35_eval.py" not in args]


def finished_count() -> int:
    if not RESULT_ROOT.exists():
        return 0
    return sum(1 for _ in RESULT_ROOT.rglob("result.txt"))


def total_count() -> int:
    with TEST_META.open("r", encoding="utf-8") as file_obj:
        meta = json.load(file_obj)
    return sum(len(examples) for examples in meta.values())


def success_rate() -> float:
    scores = []
    if RESULT_ROOT.exists():
        for result_file in RESULT_ROOT.rglob("result.txt"):
            try:
                scores.append(float(result_file.read_text(encoding="utf-8").strip()))
            except Exception:
                scores.append(0.0)
    return (sum(scores) / len(scores) * 100.0) if scores else 0.0


def vllm_ok() -> bool:
    proc = subprocess.run(
        [
            "curl",
            "--noproxy",
            "*",
            "-sS",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
            "--max-time",
            "15",
            "http://127.0.0.1:18011/v1/models",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.stdout.strip() == "200"


def prepare_key() -> None:
    KEY_DST.parent.mkdir(parents=True, exist_ok=True)
    if not KEY_DST.exists() and KEY_SRC.exists():
        shutil.copyfile(KEY_SRC, KEY_DST)
    if KEY_DST.exists():
        KEY_DST.chmod(0o600)


def start_process(command: list[str], output_path: Path, env: dict[str, str] | None = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = output_path.open("a", encoding="utf-8")
    subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def stop_pids(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def clean_orphan_docker_vms() -> None:
    proc = subprocess.run(
        ["docker", "ps", "-q", "--filter", "ancestor=happysixd/osworld-docker"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    container_ids = [item for item in proc.stdout.splitlines() if item.strip()]
    if not container_ids:
        return
    subprocess.run(["docker", "stop", *container_ids], cwd=ROOT, check=False)
    subprocess.run(["docker", "rm", *container_ids], cwd=ROOT, check=False)


def start_tunnel() -> None:
    prepare_key()
    log("starting ssh tunnel 18011 -> evoweb:8011")
    start_process(SSH_CMD, SSH_STDOUT_PATH)


def start_eval() -> None:
    env = os.environ.copy()
    for key in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        env.pop(key, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["OSWORLD_OPENAI_TIMEOUT"] = "300"
    log("starting qwen35-base OSWorld evaluation")
    start_process(EVAL_CMD, EVAL_STDOUT_PATH, env=env)


def main() -> None:
    total = total_count()
    log(f"watchdog started; total_tasks={total}")
    while True:
        done = finished_count()
        rate = success_rate()
        eval_pids = find_pids("run_multienv_qwen35vl.py")
        ssh_pids = find_pids("18011:127.0.0.1:8011")
        api_ok = vllm_ok()
        log(
            "status "
            f"done={done}/{total} success_rate={rate:.2f}% "
            f"eval_pids={eval_pids or 'none'} ssh_pids={ssh_pids or 'none'} vllm_ok={api_ok}"
        )

        if done >= total:
            log("all tasks completed; watchdog exiting")
            return

        if not ssh_pids or not api_ok:
            if ssh_pids:
                log("vLLM check failed; restarting ssh tunnel")
                stop_pids(ssh_pids)
            start_tunnel()

        if not eval_pids:
            log("evaluation process missing; cleaning orphan docker VMs and restarting")
            clean_orphan_docker_vms()
            start_eval()

        time.sleep(60)


if __name__ == "__main__":
    main()