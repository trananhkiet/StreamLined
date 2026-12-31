"""Generate P6 from shared validation code. Run from kaggle/."""
import json
from pathlib import Path
import subprocess
import sys

RUNS = [
    ('nb1', 2023, 'legacy', '0', 'trananhkiet'),
    ('n55', 2022, 'identity', '0.3060196678', 'trananhkiet'),
    ('nb1', 2024, 'legacy', '0', 'kitit5512trn'),
    ('n22', 2022, 'permuted', '0.49209', 'kitit5512trn'),
]

if __name__ == '__main__':
    for arm, seed, mode, weight, owner in RUNS:
        tag = f'{arm}-full-{seed}'
        folder = Path('experiments') / tag
        folder.mkdir(exist_ok=True)
        meta = json.loads(Path('experiments/nb2-fresh-2024/kernel-metadata.json').read_text())
        meta.update(id=f'{owner}/streamlined-{tag}', title='Streamlined ' + tag.replace('-', ' '))
        (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        notebook = folder / 'train.ipynb'
        args = dict(SEED=str(seed), VALIDATION='1', TEACHER_SOURCE='mdistiller',
                    BC_MODE=mode, LAMBDA_BC=weight, EPOCHS='300', LR_MILESTONES='100,188,250')
        subprocess.run([sys.executable, 'make_variant_notebook.py', str(notebook),
                        *(f'{k}={v}' for k, v in args.items())], check=True)
        code = '\n'.join(''.join(c['source']) for c in json.loads(notebook.read_text())['cells']
                         if c['cell_type'] == 'code')
        for key, value in args.items():
            assert f'os.getenv("{key}", "{value}")' in code
        assert meta['is_private'] and meta['enable_gpu']
        compile(code, str(notebook), 'exec')
