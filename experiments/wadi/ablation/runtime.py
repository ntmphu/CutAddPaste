"""Training runtime management for WADI ablation child processes.

Modes:
* ``isolated`` (default on Kaggle): creates a Python 3.8.20 venv via ``uv`` with
  ``torch==1.7.1+cu110`` and ``salesforce-merlion==1.1.1`` (matching the V05
  runtime recorded in ``experiments/wadi/result.json``), without modifying the
  Kaggle kernel's own environment.
* ``kernel``: uses the current Python interpreter (primarily for offline smoke
  tests or environments where dependencies are already preinstalled).
"""
import importlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

V05_PYTHON = "3.8.20"
TORCH_FIND_LINKS = "https://download.pytorch.org/whl/torch_stable.html"

# V05 runtime pins: keep numpy<1.24 (avoids removed np.float/np.int/np.bool aliases
# in older Merlion/Torch) and pandas<2.0; include requests for ts_datasets imports.
V05_PACKAGES = (
    "torch==1.7.1+cu110",
    "salesforce-merlion==1.1.1",
    "numpy>=1.21,<1.24",
    "scipy>=1.7,<1.11",
    "scikit-learn>=1.0,<1.3",
    "pandas>=1.1.4,<2.0",
    "tqdm>=4.62,<5",
    "matplotlib>=3.5,<3.8",
    "requests>=2.25",
    "typing-extensions>=3.7,<4.8",
)

# The authors' requirements.txt at the paper-era commits (51c5715 .. 83acbf8, before 7a2e2dd changed the
# torch pin to 1.4.0, which contradicts its own torchvision==0.11.3). CUDA build cu113 for current GPUs.
PAPER_TORCH = "1.10.2+cu113"
PAPER_PACKAGES = (
    "torch==" + PAPER_TORCH,
    "salesforce-merlion==1.1.1",
    "numpy==1.22.1",
    "pandas==1.1.4",
    "scikit-learn==1.0.2",
    "scipy==1.7.3",
    "tqdm==4.62.3",
    "matplotlib==3.5.1",
    "requests>=2.25",
    "typing-extensions>=3.7,<4.8",
    # torch 1.10 imports ``pkg_resources.packaging`` (torch/torch_version.py); uv venvs ship no setuptools
    # and setuptools >= 70 dropped that attribute. 59.5.0 is contemporary with torch 1.10.
    "setuptools==59.5.0",
)

PAYLOAD_IMPORT_CHAIN = (
    "dataloader",
    "utils",
    "models.CutAddPaste.network.model",
    "models.CutAddPaste.trainer.trainer",
    "models.anomaly_predict",
    "conf.cut_add_paste.WADI_Configs",
    "merlion.evaluate.anomaly",
)

_PROBE_SCRIPT = r"""
import importlib, json, platform, sys
payload_dir = sys.argv[1]
if payload_dir not in sys.path:
    sys.path.insert(0, payload_dir)
for mod in %r:
    importlib.import_module(mod)
import numpy, pandas, sklearn, torch
info = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "numpy": numpy.__version__,
    "pandas": pandas.__version__,
    "sklearn": sklearn.__version__,
    "torch": torch.__version__,
    "cuda_available": bool(torch.cuda.is_available()),
    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
try:
    from importlib import metadata
    info["salesforce-merlion"] = metadata.version("salesforce-merlion")
except Exception:
    import pkg_resources
    info["salesforce-merlion"] = pkg_resources.get_distribution("salesforce-merlion").version
print("RUNTIME_PROBE_JSON " + json.dumps(info))
""" % (PAYLOAD_IMPORT_CHAIN,)


def venv_python_path(venv_dir):
    venv_dir = Path(venv_dir)
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def child_env():
    """Return clean environment variables for isolated child runs."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # Jupyter kernels export MPLBACKEND=module://matplotlib_inline.backend_inline; the child venv has no
    # matplotlib_inline and matplotlib 3.5 loads the backend on import (merlion imports pyplot). Child
    # processes never draw, so use the non-interactive backend.
    env["MPLBACKEND"] = "Agg"
    return env


def _run(cmd, env=None):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call([str(c) for c in cmd], env=env)


def _uv_cmd(tools_dir=None):
    for candidate in (
        shutil.which("uv"),
        os.path.expanduser("~/.local/bin/uv"),
        os.path.expanduser("~/.cargo/bin/uv"),
    ):
        if candidate and os.path.isfile(candidate):
            return [candidate], None
    try:
        importlib.import_module("uv")
        return [sys.executable, "-m", "uv"], None
    except ImportError:
        pass

    pip_attempts = [
        [sys.executable, "-m", "pip", "install", "-q", "uv"],
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "uv"],
    ]
    for cmd in pip_attempts:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if proc.returncode == 0:
            return [sys.executable, "-m", "uv"], None

    if tools_dir:
        target = Path(tools_dir) / "_uv_pkg"
        target.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--target", str(target), "uv"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
        )
        if proc.returncode == 0:
            uv_bin = target / "bin" / ("uv.exe" if os.name == "nt" else "uv")
            if uv_bin.is_file():
                return [str(uv_bin)], None
            extra_env = dict(os.environ)
            extra_env["PYTHONPATH"] = str(target)
            return [sys.executable, "-m", "uv"], extra_env

    raise RuntimeError(
        "Could not find or install 'uv' to create the isolated Python 3.8.20 V05 environment. "
        "On Kaggle, ensure Settings -> Internet is turned On."
    )


def probe_runtime(py_executable, payload_dir, env=None, need_cuda=False):
    """Verify full payload import chain and CUDA availability in ``py_executable``."""
    proc = subprocess.run(
        [str(py_executable), "-c", _PROBE_SCRIPT, str(Path(payload_dir).resolve())],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    out = proc.stdout or ""
    if proc.returncode != 0:
        raise RuntimeError(
            "Runtime probe failed (exit %d) in %s:\n%s" % (proc.returncode, py_executable, out)
        )
    lines = [ln for ln in out.splitlines() if ln.startswith("RUNTIME_PROBE_JSON ")]
    if not lines:
        raise RuntimeError("runtime probe produced no JSON output:\n%s" % out)
    info = json.loads(lines[-1][len("RUNTIME_PROBE_JSON "):])
    if need_cuda and not info.get("cuda_available"):
        raise RuntimeError(
            "CUDA is required but torch.cuda.is_available() is False in %s (torch=%s). "
            "Enable Kaggle Accelerator = GPU T4." % (py_executable, info.get("torch"))
        )
    return info


def _can_connect(host, port=443, timeout=4.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _find_existing_py38(uv, uv_env):
    """Return an existing local Python 3.8 executable path, or None."""
    for candidate in (shutil.which("python3.8"), "/usr/bin/python3.8", "/usr/local/bin/python3.8"):
        if candidate and os.path.isfile(candidate):
            return candidate
    proc = subprocess.run(
        uv + ["python", "find", "3.8"],
        env=uv_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip().splitlines()[0]
    return None


def _ensure_py38_venv(venv_path, uv, uv_env, env):
    """Create a Python 3.8 venv using local Python 3.8, uv standalone, or conda fallback."""
    existing_py38 = _find_existing_py38(uv, uv_env)
    if existing_py38:
        _run(uv + ["venv", "--clear", "--python", existing_py38, str(venv_path)], env=uv_env or env)
        return

    gh_ok = _can_connect("github.com")
    pypi_ok = _can_connect("pypi.org")
    if not gh_ok and not pypi_ok:
        raise RuntimeError(
            "No outbound internet connection in this session (github.com and pypi.org both timed out). "
            "On Kaggle, open the right sidebar -> Notebook options / Settings -> turn ON 'Internet' "
            "(phone verification may be required by Kaggle), then re-run."
        )

    try:
        if not gh_ok:
            raise RuntimeError("github.com unreachable")
        _run(uv + ["python", "install", V05_PYTHON], env=uv_env or env)
        _run(uv + ["venv", "--clear", "--python", V05_PYTHON, str(venv_path)], env=uv_env or env)
        return
    except Exception as uv_exc:
        conda_bin = next(
            (c for c in (
                shutil.which("mamba"),
                shutil.which("conda"),
                "/opt/conda/bin/mamba",
                "/opt/conda/bin/conda",
                "/usr/local/bin/conda",
            ) if c and os.path.isfile(c)),
            None,
        )
        if conda_bin:
            print(
                "uv python install %s failed (%s); trying %s fallback..." % (V05_PYTHON, uv_exc, conda_bin),
                flush=True,
            )
            for py_ver in (V05_PYTHON, "3.8"):
                proc = subprocess.run(
                    [conda_bin, "create", "-y", "-p", str(venv_path), "python=%s" % py_ver],
                    env=env,
                )
                if proc.returncode == 0 and venv_python_path(venv_path).is_file():
                    return
        raise RuntimeError(
            "Failed to install Python %s (github.com reachable=%s, pypi.org reachable=%s): %s. "
            "On Kaggle, verify Settings -> Internet is On (not blocked/throttled) and retry."
            % (V05_PYTHON, gh_ok, pypi_ok, uv_exc)
        ) from uv_exc


def bootstrap(mode="isolated", payload_dir=".", venv_dir="/tmp/cap_wadi_ablation_py38",
              need_cuda=True, install_kernel_merlion=False, packages=V05_PACKAGES):
    """Prepare training runtime and return ``(python_executable, env, runtime_info)``.

    ``packages`` selects the isolated environment: ``V05_PACKAGES`` (default) or ``PAPER_PACKAGES``.
    Use a different ``venv_dir`` per package set.
    """
    env = child_env()
    uv_cmd_pair = None
    if mode == "kernel":
        py = Path(sys.executable)
        if install_kernel_merlion:
            try:
                importlib.import_module("merlion")
            except ImportError:
                _run([str(py), "-m", "pip", "install", "-q", "salesforce-merlion==1.1.1"], env=env)
        else:
            missing = [m for m in ("torch", "merlion", "sklearn", "pandas", "numpy")
                       if importlib.util.find_spec(m) is None]
            if missing:
                raise RuntimeError(
                    "Kernel Python (%s) is missing required module(s): %s. "
                    "Use RUNTIME='isolated' (with Internet On on Kaggle) to run inside the "
                    "Python 3.8.20 V05 environment." % (py, ", ".join(missing))
                )
    elif mode == "isolated":
        venv_path = Path(venv_dir)
        py = venv_python_path(venv_path)
        ready_stamp = venv_path / ".v05_ready"
        # The stamp records the package set, so a changed set is installed again in a reused session.
        stamp_text = "ok\n" if tuple(packages) == V05_PACKAGES else "\n".join(packages) + "\n"
        if not (py.is_file() and ready_stamp.is_file() and ready_stamp.read_text(encoding="utf-8") == stamp_text):
            uv, uv_env = _uv_cmd(tools_dir=venv_path.parent)
            uv_cmd_pair = (uv, uv_env)
            _ensure_py38_venv(venv_path, uv, uv_env, env)
            _run(
                uv + [
                    "pip", "install", "--python", str(py),
                    "--index-strategy", "unsafe-best-match",
                    "--find-links", TORCH_FIND_LINKS,
                ] + list(packages),
                env=uv_env or env,
            )
            ready_stamp.write_text(stamp_text, encoding="utf-8")
    else:
        raise ValueError("RUNTIME must be 'isolated' or 'kernel', got %r" % (mode,))

    info = probe_runtime(py, payload_dir, env=env, need_cuda=need_cuda)
    info["mode"] = mode
    info["v05_runtime"] = (
        mode == "isolated"
        and info["python"].startswith(V05_PYTHON)
        and info["torch"] == "1.7.1+cu110"
        and info["salesforce-merlion"] == "1.1.1"
    )
    info["paper_runtime"] = (
        mode == "isolated"
        and info["python"].startswith(V05_PYTHON)
        and info["torch"] == PAPER_TORCH
        and info["salesforce-merlion"] == "1.1.1"
    )
    if mode == "isolated":
        try:
            uv, uv_env = uv_cmd_pair or _uv_cmd(tools_dir=Path(venv_dir).parent)
            freeze = subprocess.check_output(
                uv + ["pip", "freeze", "--python", str(py)], env=uv_env or env, universal_newlines=True
            ).splitlines()
            info["freeze"] = freeze
        except Exception as exc:
            info["freeze"] = ["unavailable: %s" % exc]

    summary = {k: v for k, v in info.items() if k != "freeze"}
    print("Training runtime:", json.dumps(summary, indent=2), flush=True)
    return str(py), env, info
