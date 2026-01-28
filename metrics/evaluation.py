
"""
Basic information retrieval metric implementations used by the evaluation
module. Provides nDCG, MRR, precision/recall, MAP, and a simple ambiguity
resolution scoring helper.
"""
from typing import List, Sequence, Dict, Tuple
import math

def _dcg_at_k(rels: Sequence[float], k: int) -> float:
	"""Discounted cumulative gain for a list of relevance scores."""
	dcg = 0.0
	for i in range(min(len(rels), k)):
		rel = float(rels[i])
		denom = math.log2(i + 2)  # ranks are 1-based
		dcg += (2 ** rel - 1.0) / denom
	return dcg

def _idcg_at_k(num_relevant: int, k: int) -> float:
	"""Ideal DCG for binary relevance (all relevant items at top)."""
	ideal_rels = [1.0] * min(num_relevant, k)
	return _dcg_at_k(ideal_rels, k)

def ndcg_at_k(relevance_scores: Sequence[float], k: int = 10) -> float:
	"""Compute nDCG@k for a single ranked list of (binary) relevance scores.

	Args:
		relevance_scores: ranked list of relevance labels (1 or 0)
		k: cutoff
	Returns:
		nDCG value in [0,1]
	"""
	if not relevance_scores:
		return 0.0

	dcg = _dcg_at_k(relevance_scores, k)
	num_rel = int(sum(1 for r in relevance_scores if r))
	idcg = _idcg_at_k(num_rel, k)
	return float(dcg / idcg) if idcg > 0 else 0.0

def mean_reciprocal_rank(relevance_lists: Sequence[Sequence[int]], cutoff: int = 10) -> float:
	"""Compute MRR over a list of relevance lists.

	Each element in `relevance_lists` is a ranked list of binary relevances.
	"""
	if not relevance_lists:
		return 0.0

	rr_sum = 0.0
	for rels in relevance_lists:
		rr = 0.0
		for idx, r in enumerate(rels[:cutoff]):
			if r:
				rr = 1.0 / (idx + 1)
				break
		rr_sum += rr
	return float(rr_sum / len(relevance_lists))

def recall_at_k(relevance_scores: Sequence[int], total_relevant: int, k: int = 100) -> float:
	"""Recall@k for a single query.

	Args:
		relevance_scores: ranked list of binary relevance labels
		total_relevant: total number of relevant documents for the query
		k: cutoff
	"""
	if total_relevant <= 0:
		return 0.0
	retrieved_relevant = int(sum(1 for r in relevance_scores[:k] if r))
	return float(retrieved_relevant) / float(total_relevant)

def precision_at_k(relevance_scores: Sequence[int], k: int = 10) -> float:
	"""Precision@k for a single query."""
	if not relevance_scores:
		return 0.0
	denom = min(k, len(relevance_scores))
	num_rel = int(sum(1 for r in relevance_scores[:k] if r))
	return float(num_rel) / float(denom) if denom > 0 else 0.0

def mean_average_precision(relevance_lists: Sequence[Sequence[int]]) -> float:
	"""Mean Average Precision (MAP) over multiple queries."""
	if not relevance_lists:
		return 0.0

	ap_sum = 0.0
	for rels in relevance_lists:
		num_rel = 0
		sum_prec = 0.0
		for idx, r in enumerate(rels):
			if r:
				num_rel += 1
				sum_prec += num_rel / float(idx + 1)
		ap = (sum_prec / num_rel) if num_rel > 0 else 0.0
		ap_sum += ap
	return float(ap_sum / len(relevance_lists))

def calculate_ambiguity_resolution_score(predictions: Sequence[Sequence[Tuple[int, float]]],
										 ground_truth: Dict[int, Sequence[str]],
										 k: int = 10) -> float:
	"""Simple ambiguity-resolution score: average precision@k across queries present in ground_truth.

	Args:
		predictions: list of predicted ranked lists; each element is list of (doc_idx, score)
		ground_truth: mapping from query index to list of relevant document ids (strings)
		k: cutoff for evaluation
	Returns:
		Score in [0,1]
	"""
	if not predictions or not ground_truth:
		return 0.0

	scores = []
	for q_idx, pred in enumerate(predictions):
		if q_idx not in ground_truth:
			continue
		gt_set = set(ground_truth[q_idx])
		pred_ids = [str(doc_id) for doc_id, _ in pred[:k]]
		if not pred_ids:
			scores.append(0.0)
			continue
		relevant_in_topk = len(set(pred_ids) & gt_set)
		scores.append(relevant_in_topk / float(len(pred_ids)))

	return float(sum(scores) / len(scores)) if scores else 0.0

__all__ = [
	'ndcg_at_k',
	'mean_reciprocal_rank',
	'recall_at_k',
	'precision_at_k',
	'mean_average_precision',
	'calculate_ambiguity_resolution_score'
]

