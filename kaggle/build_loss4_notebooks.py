"""Build private validation notebooks from the registered calibration and bank."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parent


def build():
    data = ROOT / "experiments" / "anchors"
    weights = json.loads((data / "calibration.json").read_text())
    for run, mode, owner in [("2","prototype","trananhkiet"), ("3","random","trananhkiet"),
                             ("1","class_corr","kitit5512trn")]:
        folder = ROOT / "experiments" / f"n4{run}"
        folder.mkdir(exist_ok=True)
        meta = json.loads((ROOT / "experiments/nb2/kernel-metadata.json").read_text())
        meta.update(id=f"{owner}/streamlined-n4-{run}-probe-2022", title=f"Streamlined N4 {run} Probe 2022")
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
        out = folder / "train.ipynb"
        subprocess.run([sys.executable, str(ROOT / "make_variant_notebook.py"), str(out),
                        "SEED=2022", "EPOCHS=60", "VALIDATION=1", "TEACHER_SOURCE=mdistiller",
                        "LR_MILESTONES=20,38,50", "LAMBDA_BC=0", "LOSS4_MODE="+mode,
                        "LOSS4_WEIGHT="+str(weights[mode]["weight"])], check=True)
        if mode == "prototype":
            bank = (data / "anchors.json").read_bytes()
            digest = hashlib.sha256(bank).hexdigest()
            encoded = base64.b64encode(zlib.compress(bank)).decode()
            code = ["# Frozen training-only teacher prototypes from build_anchors.py\n",
                    "import base64, zlib\n", "payload = (\n"]
            code.extend(f"    '{encoded[i:i+100]}'\n" for i in range(0, len(encoded), 100))
            code += [")\n", "bank_bytes = zlib.decompress(base64.b64decode(payload))\n",
                     f"assert hashlib.sha256(bank_bytes).hexdigest() == '{digest}'\n",
                     "(WORK_DIR / 'anchors.json').write_bytes(bank_bytes)\n"]
            notebook = json.loads(out.read_text())
            assert "SUMMARY = run_experiment()" in "".join(notebook["cells"][-1]["source"])
            notebook["cells"].insert(-1, dict(cell_type="code", metadata={}, source=code,
                                              execution_count=None, outputs=[]))
            out.write_text(json.dumps(notebook, indent=1)+"\n")


if __name__ == "__main__":
    build()
