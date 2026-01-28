#!/usr/bin/env python3
"""Run a small experiment grid over index types and JEPA toggle, saving per-run JSON results."""
import os
import sys
import argparse
import subprocess
import json
from itertools import product


def run_single(dataset, index_type, disable_jepa, seed, out_dir, extra_args=None):
    out_name = f"grid_{index_type}_{'nojepa' if disable_jepa else 'jepa'}_s{seed}.json"
    out_path = os.path.join(out_dir, out_name)

    cmd = [sys.executable, 'scripts/run_synthetic_eval.py',
           '--dataset', dataset,
           '--no-subset',
           '--index-type', index_type,
           '--seed', str(seed),
           '--result-path', out_path,
           '--use-kmp-dup-ok']

    if disable_jepa:
        cmd.append('--disable-jepa')

    if extra_args:
        cmd.extend(extra_args)

    print('Running:', ' '.join(cmd))
    proc = subprocess.run(cmd)
    return proc.returncode, out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out-dir', default='results/grid')
    parser.add_argument('--index-types', nargs='+', default=['Flat','IVF','HNSW'])
    parser.add_argument('--nojepa', action='store_true', help='Include a no-JEPA run')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--extra-args', nargs='*', help='Extra args to pass to each run')

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    toggles = [False, True] if not args.nojepa else [False]
    results = []

    for index_type, disable_jepa, seed in product(args.index_types, toggles, args.seeds):
        rc, out_path = run_single(args.dataset, index_type, disable_jepa, seed, args.out_dir, args.extra_args)
        entry = {
            'index_type': index_type,
            'disable_jepa': disable_jepa,
            'seed': seed,
            'returncode': rc,
            'result_path': out_path
        }
        results.append(entry)

    # Save grid manifest
    with open(os.path.join(args.out_dir, 'grid_manifest.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('Grid finished. Manifest saved to', os.path.join(args.out_dir, 'grid_manifest.json'))


if __name__ == '__main__':
    main()
