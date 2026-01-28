#!/usr/bin/env python3
"""Fine-tune JEPA using Apple MPS (when available) or CPU/CUDA.

This script can fine-tune the whole JEPA model or only the predictor+projection
layers. It loads a checkpoint, trains on qrels-derived (query, doc) pairs,
and saves an updated checkpoint.
"""
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn

from models.jepa_predictor import VL_JEPA


def choose_device(preferred: str = None):
    if preferred == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    if preferred == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    # fallback to mps if available
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def build_pairs_from_qrels(qids, doc_ids, qrels):
    docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    qid_to_idx = {qid: idx for idx, qid in enumerate(qids)}
    pairs = []
    for qid, rels in qrels.items():
        qidx = qid_to_idx.get(qid)
        if qidx is None:
            continue
        if isinstance(rels, dict):
            for did, score in rels.items():
                if score > 0 and did in docid_to_idx:
                    pairs.append((qidx, docid_to_idx[did]))
        else:
            for entry in rels:
                try:
                    did = entry[0]
                    score = entry[1]
                except Exception:
                    continue
                if score > 0 and did in docid_to_idx:
                    pairs.append((qidx, docid_to_idx[did]))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, choices=['mps','cuda','cpu','auto'], default='auto')
    parser.add_argument('--proj-only', action='store_true', help='Train only projection+predictor layers')
    parser.add_argument('--lambda-reg', type=float, default=0.1)
    parser.add_argument('--val-dataset', type=str, default=None, help='Optional validation dataset pickle')
    parser.add_argument('--val-interval', type=int, default=1, help='Validate every N epochs')
    args = parser.parse_args()

    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)

    q_embs = np.array(data.get('query_embeddings', []), dtype='float32')
    d_embs = np.array(data.get('doc_embeddings', []), dtype='float32')
    qids = data.get('query_ids', [])
    doc_ids = data.get('doc_ids', [])
    qrels = data.get('qrels', {})

    if q_embs.size == 0 or d_embs.size == 0:
        raise RuntimeError('Dataset must contain query_embeddings and doc_embeddings')

    emb_dim = q_embs.shape[1]

    # instantiate JEPA model directly (avoid importing retrieval engine/faiss)
    jepa = VL_JEPA(substrate_dim=emb_dim, query_dim=emb_dim, doc_dim=emb_dim)
    jepa.load_checkpoint(args.checkpoint)

    device = choose_device('mps' if args.device == 'auto' else args.device)
    print('Using device:', device)
    jepa.to(device)

    # Build training pairs
    pairs = build_pairs_from_qrels(qids, doc_ids, qrels)
    if not pairs:
        # fallback to random pairs
        rng = np.random.RandomState(0)
        for qi in range(len(q_embs)):
            pairs.append((qi, int(rng.randint(0, len(d_embs)))))

    print(f'Found {len(pairs)} training pairs; epochs={args.epochs}, batch_size={args.batch_size}')

    # Prepare tensors
    q_tensor_all = torch.from_numpy(q_embs)
    d_tensor_all = torch.from_numpy(d_embs)
    substrate_vec = torch.zeros(emb_dim)

    # Freeze or unfreeze parameters
    if args.proj_only:
        for name, p in jepa.named_parameters():
            p.requires_grad = False
        # enable predictor and projection
        for p in jepa.predictor.parameters():
            p.requires_grad = True
        for p in jepa.intent_projection.parameters():
            p.requires_grad = True
        print('Training projection+predictor only')
    else:
        for p in jepa.parameters():
            p.requires_grad = True
        print('Training full JEPA model')

    # Optimizer on trainable params
    trainable = [p for p in jepa.parameters() if p.requires_grad]
    # Use a stable optimizer on MPS: prefer SGD on MPS to avoid some AdamW/MPS issues
    if device.type == 'mps':
        optimizer = torch.optim.SGD(trainable, lr=max(args.lr, 1e-3), momentum=0.9)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    # Training loop
    n = len(pairs)
    batch_size = args.batch_size
    # load val dataset if provided
    val_data = None
    if args.val_dataset:
        with open(args.val_dataset, 'rb') as vf:
            val_data = pickle.load(vf)
            val_q_embs = np.array(val_data.get('query_embeddings', []), dtype='float32')
            val_d_embs = np.array(val_data.get('doc_embeddings', []), dtype='float32')
            val_qids = val_data.get('query_ids', [])
            val_doc_ids = val_data.get('doc_ids', [])
            val_qrels = val_data.get('qrels', {})
        best_val_ndcg = -1.0
    for epoch in range(args.epochs):
        start = time.time()
        np.random.shuffle(pairs)
        epoch_loss = 0.0
        batch_count = 0
        for i in range(0, n, batch_size):
            batch = pairs[i:i+batch_size]
            batch_count += 1
            q_idx = [p[0] for p in batch]
            d_idx = [p[1] for p in batch]

            queries_tensor = q_tensor_all[q_idx].to(device)
            docs_tensor = d_tensor_all[d_idx].to(device)
            substrates = torch.stack([substrate_vec.to(device) for _ in range(len(batch))]).to(device)

            jepa.train()
            loss, loss_dict = jepa(substrates, queries_tensor, docs_tensor, lambda_reg=args.lambda_reg)
            # detect NaNs immediately and dump diagnostics
            if torch.isnan(loss) or torch.isinf(loss):
                print(f'Encountered NaN/Inf loss at epoch {epoch+1}, batch starting index {i}')
                print('loss:', loss)
                # inspect tensors
                print('queries_tensor nan?', torch.isnan(queries_tensor).any().item(), 'docs_tensor nan?', torch.isnan(docs_tensor).any().item())
                print('context_rep nan?', torch.isnan(loss_dict['context_rep']).any().item())
                print('predicted_rep nan?', torch.isnan(loss_dict['predicted_rep']).any().item())
                print('target_rep nan?', torch.isnan(loss_dict['target_rep']).any().item())
                # save checkpoint for inspection
                jepa.save_checkpoint(args.out + '.nan_debug.pth')
                print('Saved debug checkpoint to', args.out + '.nan_debug.pth')
                return
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            try:
                jepa.update_target_encoder()
            except Exception:
                pass
            epoch_loss += float(loss.item())

        scheduler.step()
        dur = time.time() - start
        avg_loss = (epoch_loss / batch_count) if batch_count > 0 else 0.0
        print(f'Epoch {epoch+1}/{args.epochs} - loss_sum: {epoch_loss:.4f} - loss_avg: {avg_loss:.6f} - batches: {batch_count} - time: {dur:.1f}s - lr: {scheduler.get_last_lr()[0]:.3e}')

        # Validation pass
        if val_data is not None and ((epoch + 1) % args.val_interval == 0):
            # predict intents for val queries in batches
            jepa.eval()
            with torch.no_grad():
                q_preds = []
                batch_v = 256
                for i in range(0, len(val_q_embs), batch_v):
                    qbatch = torch.from_numpy(val_q_embs[i:i+batch_v]).float().to(device)
                    substrates = torch.zeros((qbatch.shape[0], qbatch.shape[1]), device=device)
                    # compute per-sample predictions
                    out_batch = []
                    for j in range(qbatch.shape[0]):
                        vec = jepa.predict_intent_embedding(substrate=substrates[j], query=qbatch[j])
                        out_batch.append(vec.detach().cpu().numpy())
                    q_preds.append(np.vstack(out_batch))
                q_preds = np.vstack(q_preds)

            # compute nDCG@10 on val set (simple numpy-based evaluation)
            q_norm = q_preds / (np.linalg.norm(q_preds, axis=1, keepdims=True) + 1e-12)
            d_norm = val_d_embs / (np.linalg.norm(val_d_embs, axis=1, keepdims=True) + 1e-12)
            import math
            total_ndcg = 0.0
            count_q = 0
            for qi in range(len(q_norm)):
                qid = val_qids[qi] if qi < len(val_qids) else str(qi)
                rels = val_qrels.get(qid, {})
                if isinstance(rels, dict):
                    relevant = [val_doc_ids.index(did) for did, sc in rels.items() if sc > 0 and did in val_doc_ids]
                else:
                    relevant = []
                    for entry in rels:
                        try:
                            did = entry[0]; sc = entry[1]
                        except Exception:
                            continue
                        if sc > 0 and did in val_doc_ids:
                            relevant.append(val_doc_ids.index(did))
                if len(relevant) == 0:
                    continue
                count_q += 1
                sims = (q_norm[qi:qi+1] @ d_norm.T).ravel()
                top_idx = np.argpartition(-sims, 9)[:10]
                top_sorted = top_idx[np.argsort(-sims[top_idx])]
                gains = [1.0 if idx in relevant else 0.0 for idx in top_sorted]
                dcg = sum((g / math.log2(i+2)) for i, g in enumerate(gains))
                R = len(relevant)
                idcg = sum((1.0 / math.log2(i+2)) for i in range(min(R, 10)))
                ndcg = dcg / idcg if idcg > 0 else 0.0
                total_ndcg += ndcg
            val_ndcg = (total_ndcg / count_q) if count_q > 0 else 0.0
            print(f'  Validation nDCG@10: {val_ndcg:.6f} on {count_q} queries')
            # save best checkpoint
            if val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                best_path = args.out + '.best.pth'
                jepa.save_checkpoint(best_path)
                print('  Saved best checkpoint to', best_path)

    # Save checkpoint
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    jepa.save_checkpoint(args.out)
    print('Saved fine-tuned checkpoint to', args.out)


if __name__ == '__main__':
    main()
