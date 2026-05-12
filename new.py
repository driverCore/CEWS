import os
import math
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

NUM_CHANNELS = 20


def generate_lcg_sequence(length: int, seed: int = 22):
    a = 1664525
    c = 1013904223
    m = 2 ** 32
    state = int(seed)
    seq = []
    for _ in range(length):
        state = (a * state + c) % m
        seq.append(int(state % NUM_CHANNELS))
    return np.array(seq, dtype=int)


def simulate_agent_predictions(targets, start_prob=0.05, end_prob=0.9, seed=22):
    rng = np.random.default_rng(seed)
    n = len(targets)
    probs = np.linspace(start_prob, end_prob, n)
    preds = np.empty(n, dtype=int)
    matches = np.zeros(n, dtype=bool)
    for i in range(n):
        if rng.random() < probs[i]:
            preds[i] = targets[i]
            matches[i] = True
        else:
            # pick a random wrong channel
            choices = list(range(NUM_CHANNELS))
            choices.remove(int(targets[i]))
            preds[i] = rng.choice(choices)
    return preds, matches


def build_history_features(channels, hist_len=8):
    # convert sliding window of past channels into flattened one-hot vectors
    n = len(channels)
    rows = []
    valid_idx = []
    for i in range(hist_len, n - 1):
        window = channels[i - hist_len: i]
        vec = np.zeros(hist_len * NUM_CHANNELS, dtype=float)
        for j, ch in enumerate(window):
            vec[j * NUM_CHANNELS + int(ch)] = 1.0
        rows.append(vec)
        valid_idx.append(i)
    return np.vstack(rows), np.array(valid_idx, dtype=int)


def plot_tsne(X, labels, matches, out_path):
    print("Running t-SNE (this may take a few seconds)...")
    tsne = TSNE(n_components=2, perplexity=30,
                max_iter=1000, init='pca', random_state=22)
    Z = tsne.fit_transform(X)

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=labels,
                     cmap='tab20', s=18, alpha=0.85)
    cb = plt.colorbar(sc, ticks=range(NUM_CHANNELS))
    cb.set_label('Target channel')

    # overlay matches as black edge for points where agent prediction matched target
    matched = matches.astype(bool)
    if matched.any():
        plt.scatter(Z[matched, 0], Z[matched, 1], facecolors='none',
                    edgecolors='k', s=22, linewidths=0.6, label='agent match')

    plt.title('State-space clusters (t-SNE) — historical hop buffer')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved t-SNE plot to: {out_path}")


def main():
    # parameters
    total_steps = 2400
    seed = 22
    hist_len = 8

    # generate deterministic hopping sequence (LCG)
    channels = generate_lcg_sequence(total_steps + 10, seed=seed)

    # define targets (e.g., latency of 2 steps ahead)
    latency = 2
    targets = channels[latency: latency + total_steps]

    # simulate agent predictions that improve over time
    preds, matches = simulate_agent_predictions(
        targets, start_prob=0.02, end_prob=0.92, seed=seed)

    # build history features (use the raw channel history preceding each prediction)
    X, idx = build_history_features(channels, hist_len=hist_len)

    # align labels and matches with X rows
    # Trim any extra rows so indexing into `targets` (length `total_steps`) is safe.
    max_rows = min(X.shape[0], len(targets))
    X = X[:max_rows]
    idx = idx[:max_rows]

    aligned_targets = targets[idx - hist_len]
    aligned_matches = matches[idx - hist_len]

    out_path = os.path.join(os.path.dirname(__file__), 'tsne_clusters.png')
    plot_tsne(X, aligned_targets, aligned_matches, out_path)


if __name__ == '__main__':
    main()
