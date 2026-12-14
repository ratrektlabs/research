import numpy as np
import torch
import torch.nn as nn

def mutual_information(x, y, nx: int, ny: int) -> float:
    """Plug-in MI in bits. Only reliable when nx*ny is small relative to N."""
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (np.asarray(x), np.asarray(y)), 1.0)
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (px @ py)[nz])).sum())

def code_rule_mi_matrix(code_digits, rule_ids, n_levels: int) -> np.ndarray:
    """I(code_dim_j ; rule_bit_k) in bits. Near-diagonal (up to permutation)
    is the evidence for claim C3, compositionality."""
    D = code_digits.shape[1]
    out = np.zeros((D, 8))
    for j in range(D):
        for k in range(8):
            bit = (np.asarray(rule_ids) >> k) & 1
            out[j, k] = mutual_information(code_digits[:, j], bit, n_levels, 2)
    return out

def linear_probe(codes, rule_ids, steps: int = 400, lr: float = 0.1) -> dict:
    """Logistic regression from the code to each of the 8 rule bits.

    Trains on the first half of the samples and reports accuracy on the
    second half. Training and scoring on the same samples would let the
    probe memorise rather than generalise, which would make an
    uninformative code look artificially informative.
    Implemented in torch -- sklearn is not available in this environment."""
    X = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
    bits = np.stack([(np.asarray(rule_ids) >> k) & 1 for k in range(8)], axis=1)
    Y = torch.as_tensor(bits, dtype=torch.float32)
    n = X.shape[0]
    split = max(1, n // 2)
    X_train, Y_train = X[:split], Y[:split]
    X_test, Y_test = X[split:], Y[split:]
    if X_test.shape[0] == 0:
        X_test, Y_test = X_train, Y_train
    model = nn.Linear(X.shape[1], 8)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(model(X_train), Y_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (model(X_test) > 0).float()
    per_bit = (pred == Y_test).float().mean(dim=0).tolist()
    exact = (pred == Y_test).all(dim=1).float().mean().item()
    return {"per_bit_acc": per_bit, "exact_rule_acc": exact}

def code_usage(indices, n_codes: int) -> dict:
    counts = np.bincount(np.asarray(indices), minlength=n_codes).astype(np.float64)
    p = counts / counts.sum()
    nz = p > 0
    entropy = float(-(p[nz] * np.log2(p[nz])).sum())
    return {"n_used": int(nz.sum()), "entropy_bits": entropy,
            "perplexity": float(2.0 ** entropy)}
