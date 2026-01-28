#!/usr/bin/env python3
import json
import os
from statistics import mean, median

RESULT_DIRS = ['results/grid_runA', 'results/grid_runB']

# Paper numbers from README
PAPER = {
    'nDCG@10': 0.782,
    'MRR': 0.415,
    'Recall@100': 0.868,
    'avg_latency_ms': 48.0,
    'throughput_qps': 220.0
}


def load_results():
    rows = []
    for d in RESULT_DIRS:
        if not os.path.exists(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.endswith('.json'):
                continue
            path = os.path.join(d, fname)
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
            except Exception:
                continue

            # filename format: grid_<Index>_{jepa|nojepa}_s<seed>.json
            parts = fname.split('_')
            if len(parts) < 4:
                continue
            index_type = parts[1]
            jepa_flag = parts[2]
            disable_jepa = (jepa_flag == 'nojepa')

            cma = data.get('CMA', {})

            rows.append({
                'file': path,
                'index_type': index_type,
                'disable_jepa': disable_jepa,
                'nDCG@10': cma.get('nDCG@10', 0.0),
                'MRR': cma.get('MRR', 0.0),
                'Recall@100': cma.get('Recall@100', 0.0),
                'avg_latency_ms': cma.get('avg_latency_ms', 0.0),
                'throughput_qps': cma.get('throughput_qps', 0.0)
            })

    return rows


def summarize(rows):
    # Group by (index_type, disable_jepa)
    groups = {}
    for r in rows:
        key = (r['index_type'], r['disable_jepa'])
        groups.setdefault(key, []).append(r)

    summary = []
    for key, items in groups.items():
        idx, nojepa = key
        ndcgs = [it['nDCG@10'] for it in items]
        mrrs = [it['MRR'] for it in items]
        recs = [it['Recall@100'] for it in items]
        lats = [it['avg_latency_ms'] for it in items]
        tps = [it['throughput_qps'] for it in items]

        summary.append({
            'index_type': idx,
            'disable_jepa': nojepa,
            'runs': len(items),
            'nDCG@10_mean': mean(ndcgs) if ndcgs else 0.0,
            'nDCG@10_median': median(ndcgs) if ndcgs else 0.0,
            'MRR_mean': mean(mrrs) if mrrs else 0.0,
            'Recall@100_mean': mean(recs) if recs else 0.0,
            'avg_latency_ms_mean': mean(lats) if lats else 0.0,
            'throughput_qps_mean': mean(tps) if tps else 0.0
        })

    return summary


def compare_to_paper(summary):
    lines = []
    for s in summary:
        lines.append(f"Index={s['index_type']}, disable_jepa={s['disable_jepa']}, runs={s['runs']}")
        for metric in ['nDCG@10_mean', 'MRR_mean', 'Recall@100_mean', 'avg_latency_ms_mean', 'throughput_qps_mean']:
            val = s.get(metric, 0.0)
            paper_val = PAPER.get(metric.replace('_mean',''), None)
            if paper_val is None:
                # handle mapping for avg_latency and throughput
                if metric == 'avg_latency_ms_mean':
                    paper_val = PAPER['avg_latency_ms']
                elif metric == 'throughput_qps_mean':
                    paper_val = PAPER['throughput_qps']

            if paper_val is not None and paper_val != 0:
                pct = (val - paper_val) / paper_val * 100.0
            else:
                pct = None

            lines.append(f"  {metric}: {val:.4f} (paper: {paper_val:.4f}) pct_delta={pct:.1f}%")
        lines.append("")

    return "\n".join(lines)


def main():
    rows = load_results()
    if not rows:
        print('No grid results found under', RESULT_DIRS)
        return

    summary = summarize(rows)
    summary_sorted = sorted(summary, key=lambda x: (x['index_type'], x['disable_jepa']))

    print('Aggregated summary for experiment grid (means across runs):\n')
    for s in summary_sorted:
        print(json.dumps(s, indent=2))

    print('\nComparison to paper numbers:\n')
    print(compare_to_paper(summary_sorted))


if __name__ == '__main__':
    main()
