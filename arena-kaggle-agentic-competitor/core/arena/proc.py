"""Runs a command with a time limit and stops the whole process tree when the
limit is reached (a plain timeout would leave worker processes running)."""
import os
import signal
import subprocess
import time


def run(cmd, cwd, env, timeout, log_handle):
    """Returns (exit_code, seconds). exit_code is None when the time limit was reached."""
    t0 = time.time()
    if len(cmd) > 1 and os.path.basename(str(cmd[1])) == "predict.py" and "ARENA_EXTERNAL_DIR" in env:
        env = env.copy()
        env.pop("ARENA_EXTERNAL_DIR")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=log_handle,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                proc.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
        code = None
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        raise
    return code, time.time() - t0
