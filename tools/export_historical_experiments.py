#!/usr/bin/env python3
"""Inspect local Git source history and export byte-exact Hearts model snapshots.

Usage from the ML-Hearts repository root:
    python tools/export_historical_experiments.py --scan
    python tools/export_historical_experiments.py --model M0 --ref m0-baseline
    python tools/export_historical_experiments.py --model M1 --ref m1-temporal

This does not fetch/pull/checkout/reset and does not modify tracked source files.
Only files written inside experiments/historical/<MODEL> are new.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

DIMS = {'M0': 115, 'M1': 172, 'M2a': 380, 'M2b': 184}
CORE = ['Final_Model.py', 'hearts_env.py']
HELPERS = ['HeartsEngine.py', 'Card.py', 'Deck.py', 'Hand.py', 'Player.py', 'Trick.py']


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    p = subprocess.run(['git', '-C', str(repo), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and p.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.decode('utf-8', 'replace').strip()}")
    return p


def snapshot(repo: Path, ref: str, filename: str) -> bytes | None:
    p = git(repo, 'show', f'{ref}:{filename}', check=False)
    return p.stdout if p.returncode == 0 else None


def model_dim(code: bytes) -> int | None:
    text = code.decode('utf-8-sig', 'replace')
    m = re.search(r'^\s*OBS_DIM\s*=\s*\(?\s*(\d+)\b', text, re.M)
    return int(m.group(1)) if m else None


def safe_num(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult, ast.Sub)):
        a, b = safe_num(node.left), safe_num(node.right)
        return (a+b) if isinstance(node.op, ast.Add) else ((a*b) if isinstance(node.op, ast.Mult) else a-b)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self' and node.attr == 'num_cards':
        return 52
    raise ValueError('Expression not a safe constant')


def env_dim(code: bytes) -> int | None:
    text = code.decode('utf-8-sig', 'replace')
    for var in ('self.obs_len', 'obs_len'):
        m = re.search(r'^\s*'+re.escape(var)+r'\s*=\s*([^#\n\r]+)', text, re.M)
        if m:
            try:
                return safe_num(ast.parse(m.group(1).strip(), mode='eval').body)
            except (SyntaxError, ValueError):
                pass
    return None


def scan(repo: Path) -> None:
    commits = git(repo, 'rev-list', '--all', '--', *CORE).stdout.decode().splitlines()
    seen: dict[int, list[tuple[str, str, int | None]]] = {}
    unmatched = []
    for ref in commits:
        model = snapshot(repo, ref, CORE[0])
        env = snapshot(repo, ref, CORE[1])
        if not model or not env:
            continue
        dim = model_dim(model)
        e_dim = env_dim(env)
        subject = git(repo, 'log', '-1', '--format=%s', ref).stdout.decode('utf-8', 'replace').strip()
        if dim is None:
            unmatched.append((ref[:10], subject))
        else:
            seen.setdefault(dim, []).append((ref[:10], subject, e_dim))
    print(f'Inspected {len(commits)} revisions affecting core model/environment files.\n')
    for variant, target in DIMS.items():
        candidates = seen.get(target, [])
        print(f'{variant}: expected {target} input features; {len(candidates)} potential source revisions')
        for short, subject, edim in candidates[:7]:
            validation = 'matches' if edim == target else (f'env={edim} (CHECK)' if edim is not None else 'env dimension not parsed')
            print(f'  {short}  {validation:25}  {subject}')
        if not candidates:
            print('  None found. Look for another local branch/reflog, saved files, or model-specific snapshots.')
        print()
    extras = sorted(set(seen) - set(DIMS.values()))
    if extras:
        print('Other observed model input sizes (may represent drafts):')
        for d in extras:
            print(f'  {d}: {len(seen[d])} revisions; newest {seen[d][0][0]} - {seen[d][0][1]}')
        print()
    print('Named refs supplied by the user (DO NOT assume an m2 tag means M2a or M2b):')
    for name in ['m0-baseline', 'm1-temporal', 'm2', 'phase1-stabilization']:
        p = git(repo, 'rev-parse', '--verify', '--quiet', f'{name}^{{commit}}', check=False)
        if p.returncode:
            print(f'  {name}: not available')
            continue
        ref = p.stdout.decode().strip()
        m = snapshot(repo, ref, CORE[0])
        e = snapshot(repo, ref, CORE[1])
        print(f'  {name}: {ref[:12]}  model={model_dim(m) if m else "missing"}, env={env_dim(e) if e else "missing"}')
    print('\nTo export, choose a commit/ref with the correct model AND environment dimensions.')


def export(repo: Path, model: str, ref: str, force: bool) -> Path:
    target = DIMS[model]
    commit = git(repo, 'rev-parse', '--verify', f'{ref}^{{commit}}').stdout.decode().strip()
    contents: dict[str, bytes] = {}
    for filename in CORE:
        src = snapshot(repo, commit, filename)
        if src is None:
            raise ValueError(f'{filename} does not exist at Git reference {ref} ({commit[:12]}).')
        contents[filename] = src
    mdim, edim = model_dim(contents[CORE[0]]), env_dim(contents[CORE[1]])
    if mdim != target:
        raise ValueError(f'Ref {ref} has model OBS_DIM={mdim}; {model} requires {target}. Not exporting with a misleading label.')
    if edim is not None and edim != target:
        raise ValueError(f'Ref {ref} has environment obs_len={edim}; {model} requires {target}. Not exporting mismatched files.')
    # If env size cannot be statically determined, don't silently call the pair verified.
    if edim is None:
        raise ValueError('Could not verify the historical environment observation length; inspect this commit manually before export.')
    for filename in HELPERS:
        src = snapshot(repo, commit, filename)
        if src is not None:
            contents[filename] = src
    directory = repo / 'experiments' / 'historical' / model
    if directory.exists() and any(directory.iterdir()) and not force:
        raise FileExistsError(f'{directory} exists. Use --force only after reviewing its current contents.')
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        'model': model,
        'observation_dimension': target,
        'git_reference': ref,
        'git_commit_sha': commit,
        'model_dimension_detected': mdim,
        'environment_dimension_detected': edim,
        'note': 'Exact byte-for-byte source file exports from local Git commit. Checkpoints and training outputs are not included.',
        'files_sha256': {},
    }
    for filename, content in contents.items():
        (directory / filename).write_bytes(content)
        manifest['files_sha256'][filename] = hashlib.sha256(content).hexdigest()
    (directory/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--scan', action='store_true', help='List candidate commits by observation dimensions')
    operation.add_argument('--model', choices=sorted(DIMS), help='Model name for exact historical export')
    parser.add_argument('--ref', help='Tag or commit SHA to export (required with --model)')
    parser.add_argument('--force', action='store_true', help='Overwrite an existing historical export directory')
    args = parser.parse_args()
    if args.model and not args.ref:
        parser.error('--ref is required with --model')
    if args.scan and args.ref:
        parser.error('--ref is valid only with --model')
    cwd = Path.cwd()
    try:
        repo = Path(git(cwd, 'rev-parse', '--show-toplevel').stdout.decode('utf-8', 'replace').strip())
        if args.scan:
            scan(repo)
        else:
            directory = export(repo, args.model, args.ref, args.force)
            print(f'Exported {args.model} from {args.ref} to {directory}')
            print('Files were copied from Git objects; your current working files and branch were not changed.')
        return 0
    except (RuntimeError, ValueError, FileExistsError) as exc:
        print(f'ERROR: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
