#!/usr/bin/env python3
import pickle, numpy as np, torch, csv, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.jepa_predictor import VL_JEPA

data_path='data/trec_covid_with_large_intents.pkl'
ckpts=[
    ('calibrated','models/jepa_checkpoint_calibrated.pth','results/inspect_calibrated.csv'),
    ('proj_qrels','models/jepa_checkpoint_proj_qrels.pth','results/inspect_proj_qrels.csv'),
    ('trained_proj','models/jepa_checkpoint_trained_proj.pth','results/inspect_trained_proj.csv'),
]

with open(data_path,'rb') as f:
    data=pickle.load(f)
q_embs=np.array(data['query_embeddings'],dtype='float32')
d_embs=np.array(data['doc_embeddings'],dtype='float32')
qids=data.get('query_ids',[])
doc_ids=data.get('doc_ids',[])
qrels=data.get('qrels',{})

print('Loaded dataset:', q_embs.shape, d_embs.shape)

for name,ckpt,out in ckpts:
    print('\nRunning inspect for', name, ckpt, '->', out)
    jepa=VL_JEPA(substrate_dim=q_embs.shape[1], query_dim=q_embs.shape[1], doc_dim=d_embs.shape[1])
    jepa.load_checkpoint(ckpt)
    jepa.to('cpu')
    intents=[]
    with torch.no_grad():
        for i in range(len(q_embs)):
            q=torch.from_numpy(q_embs[i]).float()
            s=torch.zeros(q.shape[0])
            try:
                outvec=jepa.predict_intent_embedding(substrate=s, query=q)
            except Exception as e:
                print('predict failed at', i, e)
                outvec=jepa.predictor(q)
                try:
                    outvec=jepa.intent_projection(outvec)
                except Exception:
                    pass
            intents.append(outvec.detach().cpu().numpy())
    intents=np.vstack(intents)
    # diagnostics
    print('intents shape', intents.shape)
    print('intents finite all:', np.isfinite(intents).all())
    bad_intents = np.where(~np.isfinite(intents).all(axis=1))[0]
    if bad_intents.size:
        print('bad_intent_indices (first 10):', bad_intents[:10])
    print('d_embs finite all:', np.isfinite(d_embs).all(), 'any nan:', np.isnan(d_embs).any(), 'any inf:', np.isinf(d_embs).any())

    # normalize (guard against zero/inf/nan norms)
    norms = np.linalg.norm(intents, axis=1, keepdims=True)
    # replace non-finite norms with 0
    norms = np.where(np.isfinite(norms), norms, 0.0)
    norms[norms == 0] = 1.0
    I = intents / norms
    I = np.nan_to_num(I, nan=0.0, posinf=1e6, neginf=-1e6)

    d_norms = np.linalg.norm(d_embs, axis=1, keepdims=True)
    d_norms = np.where(np.isfinite(d_norms), d_norms, 0.0)
    d_norms[d_norms == 0] = 1.0
    D = d_embs / d_norms
    D = np.nan_to_num(D, nan=0.0, posinf=1e6, neginf=-1e6)
    rows=[]
    for i in range(len(q_embs)):
        sims = (I[i:i+1] @ D.T).ravel()
        top10_idx = np.argpartition(-sims,10)[:10]
        top10_min = float(sims[top10_idx].min()) if top10_idx.size>0 else float('nan')
        qid = qids[i] if i < len(qids) else str(i)
        relevant = qrels.get(qid, {})
        gt_rank=-1
        if relevant:
            rel_doc_ids=list(relevant.keys())
            rel_indices=[doc_ids.index(d) for d in rel_doc_ids if d in doc_ids]
            if rel_indices:
                best_rel_sim = sims[rel_indices].max()
                gt_rank = int(1 + (sims > best_rel_sim).sum())
        rows.append({'query_idx':i,'query_id':qid,'intent_norm':float(np.linalg.norm(intents[i])),'top10_min_sim':top10_min,'gt_rank':gt_rank})
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out,'w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=['query_idx','query_id','intent_norm','top10_min_sim','gt_rank'])
        writer.writeheader(); writer.writerows(rows)
    print('Saved', out)

print('\nDone')
