"""Build experiments/wadi/WADI_SWaT_Style.ipynb deterministically.

Two CutAddPaste-only experiments on WADI, seeds 0-9, authors' generator (e5b5f20):

A. "SWaT-branch method": the team's SWaT branch code (commit 5289703: the authors' ``cutAddPaste.py`` +
   ``run_seeds.py``) run unchanged as a script, with the SWaT branch's full-test evaluation in
   ``dataloader/dataset.py`` extended to WADI. No fast trainer.
B. "SWaT config values": the fast pipeline with the WADI study trained on the values of the authors'
   ``SWaT_Configs.py`` (kernel 8, 100 epochs, rho 0.01, e 5, zeta 10); study ``x1_cap_swat_config``.

    python -m experiments.wadi.build_swat_style_notebook          # write
    python -m experiments.wadi.build_swat_style_notebook --check  # verify the notebook is current
"""
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import textwrap

from experiments.wadi import build_ablation_notebook as B
from experiments.wadi import build_author_cap_notebook as AU
from experiments.wadi import build_fast_notebook as F

NOTEBOOK_REL = "experiments/wadi/WADI_SWaT_Style.ipynb"
SWAT_COMMIT = "52897030ae61191ac1f49f4669962fbf7b8a9e76"     # origin/dataset/swat (PhuongQuyennn, 2026-11-29)
SWAT_PATHS = ("cutAddPaste.py", "run_seeds.py", "conf", "dataloader", "models", "utils", "affiliation",
              "ts_datasets")
# Paper values for WADI, CutAddPaste row: Table 3 (RPA, PA) and Table 5 (PW, Affiliation), 10 runs, %.
PAPER_WADI_LINE = ('    "WADI": {"RPA F1": (26.58, 3.47), "PA F1": (65.20, 10.15),\n'
                   '             "Point-wise F1": (20.90, 8.43), "Affiliation F1": (71.45, 1.80)},\n')


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=str(F.REPO_ROOT))


def swat_style_files():
    """Return {path: bytes} of the SWaT branch code with the two WADI patches applied."""
    names = _git("ls-tree", "-r", "--name-only", SWAT_COMMIT, *SWAT_PATHS).decode().split()
    files = {n: _git("show", "%s:%s" % (SWAT_COMMIT, n)) for n in sorted(names)}

    gn = files["dataloader/generate_negative.py"].replace(b"\r\n", b"\n")
    assert hashlib.sha256(gn).hexdigest() == AU.AUTHOR_GENERATE_NEGATIVE_LF_SHA256, "SWaT branch generator != author"
    for cfg in ("conf/cut_add_paste/WADI_Configs.py", "conf/cut_add_paste/SWaT_Configs.py"):
        assert files[cfg] == _git("show", "%s:%s" % (AU.AUTHOR_COMMIT, cfg)), cfg + " differs from the author"

    ds = files["dataloader/dataset.py"].decode("utf-8")
    old = "    elif configs.dataset == 'SWaT':\n"
    assert ds.count(old) == 1
    files["dataloader/dataset.py"] = ds.replace(old, "    elif configs.dataset in ('SWaT', 'WADI'):\n").encode("utf-8")

    rs = files["run_seeds.py"].decode("utf-8")
    anchor = "PAPER = {\n"
    assert rs.count(anchor) == 1
    files["run_seeds.py"] = rs.replace(anchor, anchor + PAPER_WADI_LINE).encode("utf-8")
    return files


def encode_swat_bundle():
    files = swat_style_files()
    manifest = {"source_commit": SWAT_COMMIT,
                "patches": ["dataloader/dataset.py: full-test evaluation branch applies to WADI as well as SWaT",
                            "run_seeds.py: paper values for WADI"],
                "files": [{"path": p, "sha256": hashlib.sha256(b).hexdigest()} for p, b in files.items()]}
    mbytes = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            for path, data in list(files.items()) + [("BUNDLE_MANIFEST.json", mbytes)]:
                info = B._normalize(tarfile.TarInfo(path))
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


INTRO = """# CutAddPaste on WADI: SWaT-branch method and SWaT config values (seeds 0-9)

CutAddPaste only, seeds 0-9, the authors' negative generator (commit `e5b5f20`, trend index `0..r-1`).

**A. SWaT-branch method.** The code of the team's SWaT branch (`dataset/swat`, commit `5289703`): the
authors' `cutAddPaste.py` run as a script by `run_seeds.py`, one process per seed, no fast trainer.
One patch: the SWaT branch's evaluation on the whole test set in time order (validation = random 20 %
of the test windows) is applied to WADI too. Official `WADI_Configs.py`. Reports RPA, PA,
point-wise and affiliation F1 against the paper.

**B. SWaT config values.** Fast pipeline (bit-identical gate), WADI trained with the values of the
authors' `SWaT_Configs.py` that differ from WADI's: kernel 8, 100 epochs, ρ 0.01, e 5, ζ 10
(input channels stay 127). A sensitivity check, not the authors' WADI setting.

**How to run** (Kaggle, GPU T4, Internet on, WADI dataset attached): keep `MODE = "run"` and run all
cells. A takes roughly 5-10 min per seed, B about 4 min per seed. To run A and B in parallel, use two
Kaggle sessions with `RUN_A` / `RUN_B` set differently. Download `wadi_swat_style.zip`.
`MODE = "check"` runs one epoch on seed 0 only.
"""

SETTINGS = """MODE = "run"                       # "run" | "check" (1 epoch, seed 0)
SEEDS = list(range(10))
RUN_A = True                       # SWaT-branch method (original script)
RUN_B = True                       # WADI with SWaT config values (fast pipeline)
METHODS = ["CutAddPaste (SWaT config)"]
"""

REGISTER = """# Not a Table 3 row: register study x1 for this session only, compared with the paper's CutAddPaste row.
D.METHODS["CutAddPaste (SWaT config)"] = "x1_cap_swat_config"
D.PAPER_TABLE3_WADI["CutAddPaste (SWaT config)"] = D.PAPER_TABLE3_WADI["CutAddPaste"]
"""

SW_SETUP = """# Unpack the SWaT-branch code (A) and check the bundled fast-pipeline generator is the authors' (B).
SW_SHA256 = "{sha}"
SW_B64 = (
{b64}
)
_raw = base64.b64decode(SW_B64)
assert hashlib.sha256(_raw).hexdigest() == SW_SHA256, "SWaT-style bundle checksum mismatch"
SW_DIR = TMP / "cap_wadi_swat_style"
with tarfile.open(fileobj=io.BytesIO(_raw), mode="r:gz") as _tf:
    safe_extract(_tf, SW_DIR)
SW_MANIFEST = json.loads((SW_DIR / "BUNDLE_MANIFEST.json").read_text())
for _f in SW_MANIFEST["files"]:
    assert hashlib.sha256((SW_DIR / _f["path"]).read_bytes()).hexdigest() == _f["sha256"], _f["path"]
AUTHOR = json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text())["author_generate_negative"]
for _gn in (PAYLOAD_DIR / "dataloader" / "generate_negative.py", SW_DIR / "dataloader" / "generate_negative.py"):
    assert hashlib.sha256(_gn.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() == "{author_sha}", _gn
print("SWaT-branch code", SW_MANIFEST["source_commit"][:7], "| generator: authors'", AUTHOR["commit"])
check = MODE == "check"
seeds = [SEEDS[0]] if check else SEEDS
"""

RUN_A = """# A. SWaT-branch method: run_seeds.py -> cutAddPaste.py, one process per seed (resumable).
import subprocess, shutil, time
A_OUT = OUTPUT_DIR / "A_swat_branch_method"
if RUN_A:
    (SW_DIR / "data").mkdir(exist_ok=True)
    if not (SW_DIR / "data" / "wadi").exists():
        os.symlink(Path(DATA_ROOT) / "data" / "wadi", SW_DIR / "data" / "wadi")
    cmd = [PY, "-u", "run_seeds.py", "--dataset", "WADI", "--device", "cuda", "--seeds", *map(str, seeds)]
    if check:
        cmd += ["--set", "num_epoch=1", "--workdir", "check"]
    t0 = time.time()
    with open(LOG_DIR / "A_run_seeds.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=str(SW_DIR), env=dict(ENV, PYTHONIOENCODING="utf-8"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        tail = []
        for line in proc.stdout:
            log.write(line)
            tail = (tail + [line])[-60:]
            if "==========" in line or "failed" in line or "Failed" in line:
                print(line, end="", flush=True)
        code = proc.wait()
    A_HOURS = (time.time() - t0) / 3600
    print("".join(tail))
    src = SW_DIR / "check" if check else SW_DIR
    if A_OUT.exists():
        shutil.rmtree(A_OUT)
    shutil.copytree(src / "results", A_OUT / "results")
    shutil.copytree(src / "logs", A_OUT / "logs")
    O.write_json(A_OUT / "provenance.json", {"source_commit": SW_MANIFEST["source_commit"],
                 "patches": SW_MANIFEST["patches"], "generator": AUTHOR, "command": cmd, "hours": A_HOURS,
                 "runtime": RUNTIME, "mode": MODE})
    assert code == 0, f"run_seeds.py exit code {code}"
    assert not any("Failed seeds" in l for l in tail), "some seeds failed, see logs/A_run_seeds.log"
    print(f"A done in {A_HOURS:.2f} h")
"""

RUN_B = """# B. WADI with the SWaT config values (fast pipeline, bit-identical gate first).
B_OUT = OUTPUT_DIR / "B_swat_config"
if RUN_B:
    B_OUT.mkdir(parents=True, exist_ok=True)
{gate}
    KEY = {{"bundle": PAYLOAD_SHA256, "torch": RUNTIME["torch"], "gpu": RUNTIME["cuda_device"],
           "data": PREPROCESS["processed"], "generator": "author-" + AUTHOR["commit"]}}
    RESULTS = D.run_all(PY, ENV, str(PAYLOAD_DIR), CACHE_DIR, str(B_OUT), str(WORK_DIR), METHODS, seeds, KEY,
                        epochs=1 if check else None)
    failed = [r for r in RESULTS if r["status"] != "done"]
    assert not failed, failed
    notes = [f"GPU {{RUNTIME['cuda_device']}}; fast trainer bit-identical to the original: {{GATE['bit_identical']}}",
             "WADI trained with SWaT config values: kernel 8, 100 epochs, rho 0.01, e 5, zeta 10",
             "Official checkpoint rule (lowest validation loss); all 10,799 test windows in time order"]
    if check:
        notes.insert(0, "CHECK MODE: one epoch on seed 0, not research results")
    D.summarize(str(B_OUT), METHODS, seeds, notes, rules=[D.CONTROL_RULE])
    problems = D.package(str(B_OUT), str(WORK_ROOT / "B_tmp.zip"), METHODS, seeds,
                         {{"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE, "generator": AUTHOR}})
    assert not problems, problems
    print((B_OUT / "results_summary.md").read_text())
"""

FINAL = """# Reports and one archive with a SHA-256 list of every file.
import zipfile
if RUN_A:
    for p in sorted((A_OUT / "results").glob("*seeds_report*.md")):
        print(p.read_text(encoding="utf-8"))
files = {str(p.relative_to(OUTPUT_DIR)).replace(os.sep, "/"): O.sha256_file(p)
         for p in sorted(OUTPUT_DIR.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}
O.write_json(OUTPUT_DIR / "SHA256SUMS.json", files)
ZIP_PATH = WORK_ROOT / f"{OUTPUT_DIR.name}.zip"
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUTPUT_DIR.rglob("*")):
        if p.is_file():
            zf.write(p, Path(OUTPUT_DIR.name) / p.relative_to(OUTPUT_DIR))
print(f"Archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB), {len(files)} files")
"""


def build_notebook_dict(root=F.REPO_ROOT):
    data, sha, _ = AU.encode_bundle(root)
    sw_data, sw_sha = encode_swat_bundle()
    setup = (F.SETUP.replace('assert MODE in ("check", "pilot", "full"), MODE', 'assert MODE in ("check", "run"), MODE')
             .replace('OUTPUT_DIR = WORK_ROOT / ("wadi_fast_" + MODE)',
                      'OUTPUT_DIR = WORK_ROOT / ("wadi_swat_style" if MODE == "run" else "wadi_swat_style_check")')
             .replace("unknown = [m for m in METHODS if m not in D.METHODS]", REGISTER + "unknown = [m for m in METHODS if m not in D.METHODS]")
             .replace("{safe_extract}", B.safe_extract_source(root)).replace("{sha}", sha)
             .replace("{b64}", B._b64_lines(data)))
    assert 'assert MODE in ("check", "run")' in setup and "wadi_swat_style" in setup and REGISTER in setup
    sw_setup = (SW_SETUP.replace("{sha}", sw_sha).replace("{b64}", B._b64_lines(sw_data))
                .replace("{author_sha}", AU.AUTHOR_GENERATE_NEGATIVE_LF_SHA256))
    gate = textwrap.indent(F.GATE.split("\n", 1)[1].rstrip("\n").replace("OUTPUT_DIR /", "B_OUT /"), "    ")
    run_b = RUN_B.format(gate=gate)
    cells = [
        B._md(INTRO, "intro"),
        B._md("## Settings", "settings-md"),
        B._code(SETTINGS, "settings"),
        B._md("## Setup", "setup-md"),
        B._code(setup, "setup"),
        B._code(F.DATA, "data"),
        B._code(sw_setup, "swat-setup"),
        B._md("## A. SWaT-branch method", "a-md"),
        B._code(RUN_A, "run-a"),
        B._md("## B. SWaT config values", "b-md"),
        B._code(run_b, "run-b"),
        B._md("## Archive", "final-md"),
        B._code(FINAL, "final"),
    ]
    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                   "dataSources": []},
    }
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    expected = B.notebook_bytes(build_notebook_dict(F.REPO_ROOT))
    target = F.REPO_ROOT / NOTEBOOK_REL
    if "--check" in argv:
        ok = target.is_file() and target.read_bytes() == expected
        print(("OK: " if ok else "STALE: ") + str(target))
        return 0 if ok else 1
    target.write_bytes(expected)
    print("Wrote:", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
