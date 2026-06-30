"""
Experiment 2 for paper 2 v22, §11:
MLP trained on 1000 perturbed XOR points (~250 per centre), Gaussian σ=0.05L,
hard labels. Multiple seeds. Comparison against framework's closed-form cross.

The point: even with abundant data centred on the XOR pattern, MLPs don't
recover the canonical cross {α=L/2} ∪ {β=L/2}, and the boundary they find
remains seed-dependent. The framework's prediction has no such freedom.
"""

import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')  # headless-safe: only ever saves figures, never shows them
import matplotlib.pyplot as plt

# Print Unicode (σ, α, β, ∪, …) safely on any platform, including the
# default Windows console (cp1252) which would otherwise raise.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 10

# ----------------------------------------------------------------------
# Setup: torus T^2 with side length L = 2π, XOR centres, perturbation σ
# ----------------------------------------------------------------------
L = 2.0 * np.pi
sigma_rel = 0.05  # 5% of L
sigma = sigma_rel * L

centres = np.array([
    [L/4, L/4],   # +1
    [3*L/4, L/4], # -1
    [L/4, 3*L/4], # -1
    [3*L/4, 3*L/4], # +1
])
centre_labels = np.array([+1.0, -1.0, -1.0, +1.0])

N_per_centre = 250
N_total = 4 * N_per_centre  # 1000

def make_perturbed_dataset(rng):
    """Generate ~1000 points: 250 per centre, σ-Gaussian perturbations,
    labels inherited from the centre (hard labels)."""
    X_list, y_list = [], []
    for c, lbl in zip(centres, centre_labels):
        # Gaussian perturbations around the centre
        pts = c[None, :] + sigma * rng.standard_normal((N_per_centre, 2))
        # Wrap onto torus
        pts = np.mod(pts, L)
        X_list.append(pts)
        y_list.append(np.full(N_per_centre, lbl))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y

# ----------------------------------------------------------------------
# Framework's prediction (no training): closed form
# ----------------------------------------------------------------------
def framework_predict(alpha, beta):
    """Covariantly harmonic section on double-Möbius bundle, amplitude 2."""
    return 2.0 * np.cos(np.pi * alpha / L) * np.cos(np.pi * beta / L)

# ----------------------------------------------------------------------
# MLP: 2-8-8-1 with tanh, MSE loss, plain GD
# ----------------------------------------------------------------------
def init_mlp(rng):
    """Small random init."""
    return {
        'W1': rng.standard_normal((2, 8)) * 0.5,
        'b1': np.zeros(8),
        'W2': rng.standard_normal((8, 8)) * 0.5,
        'b2': np.zeros(8),
        'W3': rng.standard_normal((8, 1)) * 0.5,
        'b3': np.zeros(1),
    }

def forward(params, X):
    h1 = np.tanh(X @ params['W1'] + params['b1'])
    h2 = np.tanh(h1 @ params['W2'] + params['b2'])
    out = h2 @ params['W3'] + params['b3']
    return out.squeeze(-1), (h1, h2)

def loss_and_grads(params, X, y):
    out, (h1, h2) = forward(params, X)
    err = out - y
    loss = 0.5 * np.mean(err**2)
    N = X.shape[0]
    # backprop
    dL_dout = err / N           # (N,)
    dL_dW3 = h2.T @ dL_dout[:, None]
    dL_db3 = dL_dout.sum(keepdims=True)
    dh2 = dL_dout[:, None] * params['W3'].T  # (N, 8)
    dh2_pre = dh2 * (1 - h2**2)
    dL_dW2 = h1.T @ dh2_pre
    dL_db2 = dh2_pre.sum(axis=0)
    dh1 = dh2_pre @ params['W2'].T
    dh1_pre = dh1 * (1 - h1**2)
    dL_dW1 = X.T @ dh1_pre
    dL_db1 = dh1_pre.sum(axis=0)
    grads = {'W1': dL_dW1, 'b1': dL_db1,
             'W2': dL_dW2, 'b2': dL_db2,
             'W3': dL_dW3, 'b3': dL_db3}
    return loss, grads

def train_mlp(X, y, seed, n_epochs=20000, lr=0.05, verbose=False):
    rng = np.random.default_rng(seed)
    params = init_mlp(rng)
    losses = []
    for ep in range(n_epochs):
        loss, grads = loss_and_grads(params, X, y)
        for k in params:
            params[k] -= lr * grads[k]
        if ep % 500 == 0:
            losses.append((ep, loss))
            if verbose:
                print(f"  epoch {ep:5d}  loss={loss:.6e}")
    return params, losses

# ----------------------------------------------------------------------
# Evaluate MLP on a grid
# ----------------------------------------------------------------------
GRID_N = 200
grid_a = np.linspace(0, L, GRID_N)
grid_b = np.linspace(0, L, GRID_N)
GA, GB = np.meshgrid(grid_a, grid_b, indexing='ij')
grid_X = np.stack([GA.ravel(), GB.ravel()], axis=1)

framework_grid = framework_predict(GA, GB)

# ----------------------------------------------------------------------
# Run: same dataset, multiple seeds
# ----------------------------------------------------------------------
N_SEEDS = 4
print(f"Generating dataset: {N_total} points, σ={sigma_rel}·L = {sigma:.4f}")
data_rng = np.random.default_rng(42)  # fixed dataset across seeds
X, y = make_perturbed_dataset(data_rng)

print(f"Training {N_SEEDS} MLPs with different seeds...")
mlp_outputs = []
final_losses = []
for s in range(N_SEEDS):
    seed = 1000 + s
    print(f"  seed {seed}...")
    params, losses = train_mlp(X, y, seed=seed)
    final_loss = losses[-1][1]
    final_losses.append(final_loss)
    out_grid, _ = forward(params, grid_X)
    mlp_outputs.append(out_grid.reshape(GRID_N, GRID_N))
    print(f"    final loss = {final_loss:.6e}")

# ----------------------------------------------------------------------
# Cross-line sampling: how close is each MLP to zero along the predicted
# cross {α=L/2} ∪ {β=L/2}?
# ----------------------------------------------------------------------
cross_a = np.linspace(0, L, 100)
cross_pts_alpha = np.stack([np.full_like(cross_a, L/2), cross_a], axis=1)  # {α=L/2}
cross_pts_beta  = np.stack([cross_a, np.full_like(cross_a, L/2)], axis=1)  # {β=L/2}
cross_pts = np.concatenate([cross_pts_alpha, cross_pts_beta], axis=0)

print("\nMLP magnitudes along framework-predicted cross {α=L/2} ∪ {β=L/2}:")
print("(framework value is identically 0 on this cross by construction)")
for s in range(N_SEEDS):
    params = None
    # retrain (we didn't keep params; do it again — small cost)
    params, _ = train_mlp(X, y, seed=1000+s)
    cross_vals, _ = forward(params, cross_pts)
    print(f"  seed {1000+s}: mean |MLP| = {np.mean(np.abs(cross_vals)):.4f},  "
          f"max |MLP| = {np.max(np.abs(cross_vals)):.4f}")

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(20, 4.0))

# Framework
ax = axes[0]
levels = np.linspace(-2, 2, 21)
cf = ax.contourf(GA, GB, framework_grid, levels=levels, cmap='RdBu_r', extend='both')
ax.contour(GA, GB, framework_grid, levels=[0], colors='black', linewidths=1.5)
ax.scatter(centres[:, 0], centres[:, 1],
           c=['red' if l > 0 else 'blue' for l in centre_labels],
           s=80, edgecolors='black', linewidths=1.0, zorder=5)
ax.set_title('Framework prediction\n(closed form)', fontsize=10)
ax.set_xlim(0, L); ax.set_ylim(0, L)
ax.set_aspect('equal'); ax.set_xticks([0, L/2, L]); ax.set_yticks([0, L/2, L])
ax.set_xticklabels(['0', 'L/2', 'L']); ax.set_yticklabels(['0', 'L/2', 'L'])

# Four MLPs
for i, (s, out_grid) in enumerate(zip(range(N_SEEDS), mlp_outputs)):
    ax = axes[i+1]
    cf = ax.contourf(GA, GB, out_grid, levels=levels, cmap='RdBu_r', extend='both')
    ax.contour(GA, GB, out_grid, levels=[0], colors='black', linewidths=1.5)
    # scatter the 1000 perturbed points (small)
    ax.scatter(X[:, 0], X[:, 1],
               c=['red' if yy > 0 else 'blue' for yy in y],
               s=3, alpha=0.3)
    ax.set_title(f'MLP, seed {1000+s}\n({N_total} training pts)', fontsize=10)
    ax.set_xlim(0, L); ax.set_ylim(0, L)
    ax.set_aspect('equal'); ax.set_xticks([0, L/2, L]); ax.set_yticks([0, L/2, L])
    ax.set_xticklabels(['0', 'L/2', 'L']); ax.set_yticklabels(['0', 'L/2', 'L'])

plt.tight_layout()
plt.savefig('torus_perturbed.pdf', bbox_inches='tight')
plt.savefig('torus_perturbed.png', dpi=120, bbox_inches='tight')
print("\nSaved torus_perturbed.{pdf,png}")
plt.close()

print("\nDone.")
