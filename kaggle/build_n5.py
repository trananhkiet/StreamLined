"""Build private validation notebooks in submission order."""
import json
from pathlib import Path
import subprocess
import sys

runs = [
    ("n2-8b-full", "shrink09", "0.0026157040", "kitit5512trn"),
    ("n5-3", "isotropic", "0.0025451821", "trananhkiet"),
    ("n5-5", "identity", "0.3060196678", "trananhkiet"),
    ("n5-7", "label_gram", "0.3338081281", "kitit5512trn"),
]

if __name__ == "__main__":
    for name, mode, weight, user in runs:
        folder = Path("experiments") / name.replace("-", "")
        folder.mkdir(exist_ok=True)
        tag = name if name.endswith("full") else name + "-probe"
        meta = json.loads(Path("experiments/n28b/kernel-metadata.json").read_text())
        meta.update(id=f"{user}/streamlined-{tag}-2022",
                    title="Streamlined " + tag.replace("-", " ") + " 2022")
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        schedule = (["EPOCHS=300", "LR_MILESTONES=100,188,250"] if name.endswith("full")
                    else ["EPOCHS=60", "LR_MILESTONES=20,38,50"])
        subprocess.run([sys.executable, "make_variant_notebook.py", str(folder/"train.ipynb"),
                        "SEED=2022", "VALIDATION=1", "TEACHER_SOURCE=mdistiller",
                        "BC_MODE="+mode, "LAMBDA_BC="+weight, *schedule], check=True)
