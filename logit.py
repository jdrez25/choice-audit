"""Ridge-penalized conditional logit for repeated choice sets."""

import numpy as np


def objective(beta, x, counts, penalty):
    """Return summed loss, gradient and Hessian. Rows are choice sets."""
    scores = x @ beta
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    normalizer = weights.sum(axis=1, keepdims=True)
    log_probs = scores - np.log(normalizer)
    loss = -np.sum(counts * log_probs) + penalty * (beta @ beta) / 2

    prob = weights / normalizer
    expected = counts.sum(axis=1, keepdims=True) * prob
    grad = np.einsum("sa,sak->k", expected - counts, x) + penalty * beta

    # Each set contributes its response count times a feature covariance.
    mean = np.einsum("sa,sak->sk", prob, x)
    centered = x - mean[:, None, :]
    hess = np.einsum("sa,sai,saj->ij", expected, centered, centered)
    hess += penalty * np.eye(len(beta))
    return loss, grad, hess


def fit(x, counts, penalty=1.0, *, tol=1e-8, max_iter=50):
    """Fit grouped counts with a damped Newton step and a positive L2 penalty."""
    x = np.asarray(x, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if x.ndim != 3 or x.shape[:2] != counts.shape or not x.size or x.shape[1] < 2:
        raise ValueError("expected x[set, alternative, feature] and counts[set, alternative]")
    if not np.isfinite(x).all() or not np.isfinite(counts).all():
        raise ValueError("features and counts must be finite")
    if (counts < 0).any() or (counts != np.floor(counts)).any() or (counts.sum(axis=1) == 0).any():
        raise ValueError("each set needs nonnegative integer counts and at least one choice")
    if not (np.isfinite(penalty) and penalty > 0 and np.isfinite(tol) and tol > 0):
        raise ValueError("penalty and tolerance must be positive and finite")

    # Set-specific constants cancel. Center before multiplying by beta.
    x = x - x.mean(axis=1, keepdims=True)
    beta = np.zeros(x.shape[2])
    loss, grad, hess = objective(beta, x, counts, penalty)
    for iteration in range(max_iter + 1):
        grad_norm = np.linalg.norm(grad, ord=np.inf)
        if grad_norm <= tol:
            return beta
        if iteration == max_iter:
            break
        step = np.linalg.solve(hess, grad)
        predicted = grad @ step
        rate = 1.0
        while rate > np.finfo(float).eps:
            candidate = beta - rate * step
            trial = objective(candidate, x, counts, penalty)
            # Near the minimum, a full Newton step can improve the gradient
            # while its decrease in loss is smaller than rounding error.
            roundoff = 8 * np.spacing(loss)
            resolved = trial[0] <= loss - 1e-4 * rate * predicted
            near_minimum = (rate * predicted <= roundoff
                            and abs(trial[0] - loss) <= roundoff
                            and np.linalg.norm(trial[1], ord=np.inf) < grad_norm)
            if resolved or near_minimum:
                beta = candidate
                loss, grad, hess = trial
                break
            rate *= 0.5
        else:
            raise ArithmeticError("Newton step failed the sufficient decrease test")
    raise ArithmeticError(f"no convergence after {max_iter} Newton steps")
