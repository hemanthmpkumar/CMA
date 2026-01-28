#!/usr/bin/env python3
import pickle
import numpy as np
import statistics
import os
import csv

P = 'data/trec_covid_embedded.pkl'

def norm_rows(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    return mat / norms

def main():
    with open(P, 'rb') as f:
        raw = pickle.load(f)

    qrels = raw.get('qrels', {})
    doc_embs = np.array(raw['doc_embeddings'], dtype='float32')
    q_embs = np.array(raw['query_embeddings'], dtype='float32')

    docs_n = norm_rows(doc_embs)
    qs_n = norm_rows(q_embs)

    qids = raw.get('query_ids', [])
    doc_ids = raw.get('doc_ids', [])
    qid_to_idx = {qid: idx for idx, qid in enumerate(qids)} if qids else {str(i): i for i in range(len(qs_n))}
    docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)} if doc_ids else None

    ground_truth = {}
    for qid, items in qrels.items():
        rels = []
        iterator = items.items() if isinstance(items, dict) else items
        for doc_id, score in iterator:
            if score <= 0:
                continue
            if docid_to_idx is not None and doc_id in docid_to_idx:
                rels.append(str(docid_to_idx[doc_id]))
            else:
                rels.append(str(doc_id))
        qidx = qid_to_idx.get(qid, None)
        if qidx is None:
            try:
                qidx = int(qid)
            except Exception:
                qidx = None
        if qidx is not None:
            ground_truth[qidx] = rels

    num = min(len(qs_n), len(raw.get('queries', [])))
    GT_sims = []
    Top10_min_sims = []
    GT_ranks = []

    for i in range(num):
        gt = ground_truth.get(i, [])
        if not gt:
            continue
        try:
            gt_idx = int(gt[0])
        except Exception:
            continue
        qv = qs_n[i]
        sims = docs_n.dot(qv)
        gt_sim = float(sims[gt_idx])
        top10 = np.sort(sims)[-10:]
        top10_min = float(top10[0])
        rank = int((np.argsort(sims)[::-1] == gt_idx).nonzero()[0][0]) + 1
        GT_sims.append(gt_sim)
        Top10_min_sims.append(top10_min)
        GT_ranks.append(rank)

    print('Queries with GT present:', len(GT_sims))
    if GT_sims:
        print('GT_sim: mean={:.4f}, median={:.4f}, std={:.4f}'.format(statistics.mean(GT_sims), statistics.median(GT_sims), statistics.pstdev(GT_sims)))
        print('Top10_min_sim: mean={:.4f}, median={:.4f}, std={:.4f}'.format(statistics.mean(Top10_min_sims), statistics.median(Top10_min_sims), statistics.pstdev(Top10_min_sims)))
        count_ge = sum(1 for a,b in zip(GT_sims, Top10_min_sims) if a >= b)
        print('GT_sim >= top10_min fraction: {}/{} ({:.2f}%)'.format(count_ge, len(GT_sims), count_ge/len(GT_sims)*100))
        import numpy as _np
        arr = _np.array(GT_ranks)
        print('GT rank percentiles: 25%={}, 50%={}, 75%={}, mean={:.1f}'.format(_np.percentile(arr,25), _np.percentile(arr,50), _np.percentile(arr,75), arr.mean()))

    os.makedirs('results', exist_ok=True)
    with open('results/gt_vs_top10_stats.csv','w') as f:
        w = csv.writer(f)
        w.writerow(['gt_sim','top10_min_sim','gt_rank'])
        for a,b,c in zip(GT_sims, Top10_min_sims, GT_ranks):
            w.writerow([a,b,c])
    print('Saved results/gt_vs_top10_stats.csv')

if __name__ == '__main__':
    import csv
    main()
