"""Verify the frozen records and rerun the paper analyses without model weights."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'archive'
STUDY = Path('idea2/expansion/pythia_trace/composition/frontiers')
REPORTS = ('novelty_checks', 'review_controls', 'review_pairs', 'external_report',
           'decision_checks', 'training_sensitivity')
MODELS = {'gpt2': 'GPT-2 small', 'pythia': 'Pythia-410M',
          'smol': 'SmolLM2-360M', 'qwen': 'Qwen3-0.6B'}


def check_archive(root):
    """Check both the distribution manifest and original experiment commitments."""
    verified = {}
    for entry in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = entry.split('  ', 1)
        path = root/name
        if not path.resolve().is_relative_to(root.resolve()) or path in verified:
            raise ValueError(f'Invalid manifest path {name}')
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Missing or changed file {name}')
        verified[path] = digest

    count = 0
    for manifest in verified:
        if manifest.name.endswith('commitment.json'):
            content = json.loads(manifest.read_bytes())
            for name, digest in content.get('files', content).items():
                if verified.get(root/STUDY/name) != digest:
                    raise ValueError(f'Commitment mismatch in {manifest.name} for {name}')
                count += 1
    if (len(verified), count) != (161, 105):
        raise ValueError('Incomplete study manifest')
    return len(verified), count


def compare(expected, observed, field='report'):
    """Require the same structure and counts. Allow small floating-point variation."""
    if type(expected) is type(observed):
        if isinstance(expected, dict) and expected.keys() == observed.keys():
            for key, value in expected.items():
                compare(value, observed[key], f'{field}.{key}')
            return
        if isinstance(expected, list) and len(expected) == len(observed):
            for i, value in enumerate(expected):
                compare(value, observed[i], f'{field}[{i}]')
            return
        if isinstance(expected, float):
            if isclose(expected, observed, rel_tol=1e-7, abs_tol=1e-9):
                return
        elif expected == observed:
            return
    raise ValueError(f'Recomputed value differs at {field}. '
                     f'Expected {str(expected)[:100]}, received {str(observed)[:100]}')


def check_forest(archived, refit, *, linux_x86):
    """Both platforms must reproduce the published point ratios at three decimals."""
    reference = archived
    if linux_x86:
        reference = json.loads((ROOT/'results/reference/forest-linux-x86_64.json').read_bytes())
    compare(reference, refit, 'tree_check')
    for tag in MODELS:
        original = archived[tag]['ratio']['point']
        measured = refit[tag]['ratio']['point']
        if round(original, 3) != round(measured, 3):
            raise ValueError(f'Forest advantage changed at published precision for {tag}')
        print(f'{tag} forest ratio, archived {original:.6f}, refitted {measured:.6f}')


def summary(report):
    """Flatten the main Wikipedia comparisons. Shares are fractions, not percentages."""
    for tag, name in MODELS.items():
        row = report[tag]
        scale = row['magnitude']['all']
        factors = scale['factors']
        ratio = scale['ratio_to_augmented']['control']
        budget = row['budget']['all']
        switches = row['switches']
        blocks = row['correction']['layer']
        yield dict(model=name, joint_sets=scale['n'], control_factor=factors['control'],
                   balance_factor=factors['augmented'], factor_ratio=ratio['point'],
                   ratio_lower=ratio['ci95'][0], ratio_upper=ratio['ci95'][1],
                   control_rmse=scale['rmse']['control'], balance_rmse=scale['rmse']['augmented'],
                   candidates=budget['n'], checks=budget['verified'],
                   control_tv_share=budget['control']['tv_share'],
                   balance_tv_share=budget['augmented']['tv_share'],
                   exact_switch_hits=switches['recovered'], actual_switches=switches['true_switches'],
                   blocks_half_over_full=blocks['half_vs_full']['rms_ratio']['point'],
                   heads_half_over_full=row['correction']['head']['half_vs_full']['rms_ratio']['point'])


def reproduce(work, forest_python):
    # The original programs use fixed relative paths. Rebuild in a disposable copy.
    shutil.copytree(ARCHIVE, work, ignore=shutil.ignore_patterns('__pycache__', '.cache'))
    folder = work/STUDY/'larger'
    reports = REPORTS + (('tree_check',) if forest_python else ())
    for name in reports:
        print(f'Recomputing {name}', flush=True)
        python = forest_python if name == 'tree_check' else sys.executable
        raw = subprocess.check_output([python, name+'.py'], cwd=folder)
        target = folder/(name+'.json')
        expected, observed = json.loads(target.read_bytes()), json.loads(raw)
        if name == 'tree_check':
            linux_x86 = sys.platform == 'linux' and platform.machine() == 'x86_64'
            check_forest(expected, observed, linux_x86=linux_x86)
        else:
            compare(expected, observed, name)
        target.write_bytes(raw)

    if not forest_python:
        print('Using the archived random forest results for the sensitivity table.')
    for script in ('tables.py', 'figures.py'):
        subprocess.run([sys.executable, work/'idea2/nlpj/replication'/script], check=True)

    rows = list(summary(json.loads((folder/'external_report.json').read_bytes())))
    output = ROOT/'build'
    output.mkdir(exist_ok=True)
    for name in reports:
        shutil.copyfile(folder/(name+'.json'), output/(name+'.json'))
    for path in (work/'idea2/nlpj/source').iterdir():
        shutil.copyfile(path, output/path.name)
    with (output/'wikipedia.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        # Last-bit arithmetic differences across CPUs should not alter the CSV.
        for row in rows:
            writer.writerow({k: round(v, 12) if isinstance(v, float) else v for k, v in row.items()})
    print(f'{len(reports)} reports matched. Tables, figures and CSV are in {output}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify checksums only.')
    parser.add_argument('--forest-python', type=Path, help='Python executable in the forest environment.')
    args = parser.parse_args()
    files, entries = check_archive(ARCHIVE)
    print(f'Checked {files} files and {entries} original commitments.', flush=True)
    if args.check:
        return
    if not __debug__:
        parser.error('Run with assertions enabled.')
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
    # Keep the venv interpreter path intact even when it is a symbolic link.
    python = args.forest_python.absolute() if args.forest_python else None
    with tempfile.TemporaryDirectory() as temp:
        reproduce(Path(temp)/'archive', python)


if __name__ == '__main__':
    main()
