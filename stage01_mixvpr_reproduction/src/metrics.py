"""Exact nearest-neighbour retrieval and query-level Recall@K."""
import numpy as np
import torch


def retrieve(queries, references, top_k=10, batch_size=64, device="cpu"):
    if queries.ndim != 2 or references.ndim != 2 or queries.shape[1] != references.shape[1]:
        raise ValueError("Descriptors must be N x D arrays with the same D")
    if not len(queries) or not len(references):
        raise ValueError("Cannot retrieve from empty descriptors")
    if not np.isfinite(queries).all() or not np.isfinite(references).all():
        raise ValueError("Non-finite descriptors")
    k = min(top_k, len(references))
    if k < 1 or batch_size < 1:
        raise ValueError("top_k and batch_size must be positive")
    ref = torch.as_tensor(references, dtype=torch.float32, device=device)
    predictions, scores = [], []
    with torch.inference_mode():
        ref_norm = (ref * ref).sum(1)
        for begin in range(0, len(queries), batch_size):
            q = torch.as_tensor(queries[begin:begin + batch_size], dtype=torch.float32, device=device)
            # Exact squared L2, matching upstream FAISS IndexFlatL2.
            distances = (q * q).sum(1, keepdim=True) + ref_norm[None] - 2 * q @ ref.T
            order = torch.argsort(distances, dim=1, stable=True)[:, :k]
            predictions.append(order.cpu().numpy())
            scores.append(torch.gather(distances, 1, order).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(scores)


def recall_at_k(predictions, positives, ks=(1, 5, 10)):
    if len(predictions) != len(positives) or not len(positives):
        raise ValueError("Predictions and positive sets must have the same nonzero length")
    result, hits = {}, {}
    for k in ks:
        if k < 1 or k > predictions.shape[1]:
            raise ValueError(f"Requested R@{k} but only {predictions.shape[1]} predictions are available")
        correct = np.array([bool(set(row[:k]) & set(gt)) for row, gt in zip(predictions, positives)])
        hits[k] = correct
        result[f"R@{k}"] = float(correct.mean() * 100)
    return result, hits
