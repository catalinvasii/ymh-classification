"""
Numerical experiment for Paper 2 §11 (Experiment 1).

Produces: torus_xor_comparison.pdf (Figure 11.1), mlp_loss.pdf

Two computations:
  (1) Verify the closed-form torus XOR energy E_min = 2*pi^2 (with amplitude c=2)
      against a direct numerical integration of the covariant Dirichlet energy.
  (2) Train a small MLP on the same XOR data and compare its learned decision
      boundary against the framework's exact prediction (the cross
      {alpha = L/2} ∪ {beta = L/2}).
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# Print Unicode (π, ², ∪, …) safely on any platform, including the
# default Windows console (cp1252) which would otherwise raise.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# =====================================================================
# Part 1: Verify the closed-form energy
# =====================================================================

L = 2 * np.pi  # circumference of the torus in each direction
# Section on the double cover: phi(alpha,beta) = c * cos(pi*alpha/L) * cos(pi*beta/L)
# Antiperiodic in both alpha and beta (lives on the double-Mobius bundle).
# Amplitude c chosen so |phi(data point)| = 1.
# At (L/4, L/4): c * cos(pi/4) * cos(pi/4) = c/2; set = 1 ⇒ c = 2.

c = 2.0

def phi(alpha, beta):
    return c * np.cos(np.pi * alpha / L) * np.cos(np.pi * beta / L)

def grad_phi(alpha, beta):
    """Returns (∂α phi, ∂β phi)."""
    d_alpha = -c * (np.pi/L) * np.sin(np.pi * alpha / L) * np.cos(np.pi * beta / L)
    d_beta  = -c * (np.pi/L) * np.cos(np.pi * alpha / L) * np.sin(np.pi * beta / L)
    return d_alpha, d_beta

# Sanity check: the section evaluates to ±1 at the four XOR points
data_points = [(L/4, L/4, +1), (3*L/4, L/4, -1), (L/4, 3*L/4, -1), (3*L/4, 3*L/4, +1)]
print("Verifying XOR labels at the four data points:")
for a, b, y_expected in data_points:
    v = phi(a, b)
    print(f"  phi({a/L:.2f}*L, {b/L:.2f}*L) = {v:+.4f}, expected y = {y_expected:+d}, "
          f"match: {np.sign(v) == y_expected}")

# Numerical integration of int |D_A phi|^2 over T^2.
# Since the connection is flat in the trivialisation we work in, D_A phi = d phi locally.
# Using a high-resolution Riemann sum over the fundamental domain [0,L]x[0,L].

N = 512  # grid resolution per direction
alpha_grid = np.linspace(0, L, N, endpoint=False)
beta_grid  = np.linspace(0, L, N, endpoint=False)
dA = (L / N) ** 2  # area element

A, B = np.meshgrid(alpha_grid, beta_grid, indexing='ij')
d_alpha, d_beta = grad_phi(A, B)
integrand = d_alpha**2 + d_beta**2

E_numerical = np.sum(integrand) * dA
E_analytical = 2 * np.pi ** 2  # = c^2 * (2 pi^2 / L^2) * (L^2 / 4) with c=2 ⇒ 2 pi^2

print(f"\nNumerical energy:  {E_numerical:.6f}")
print(f"Analytical (2π²):  {E_analytical:.6f}")
print(f"Relative error:    {abs(E_numerical - E_analytical) / E_analytical:.2e}")

# =====================================================================
# Part 2: MLP comparison
# =====================================================================

print("\n" + "=" * 60)
print("Part 2: MLP on the same XOR data")
print("=" * 60)

# Embed T^2 into R^2 via (alpha, beta) coordinates.
# The MLP doesn't know about the toroidal topology — it just gets four (x, y, label) points.
# This is the honest comparison: framework uses the geometry of T^2 to find the closed-form
# section; the MLP uses gradient descent in a Cartesian view and must discover the boundary.

X_train = np.array([[L/4, L/4], [3*L/4, L/4], [L/4, 3*L/4], [3*L/4, 3*L/4]])
y_train = np.array([+1, -1, -1, +1], dtype=np.float64)

# Simple MLP: 2 - 8 - 8 - 1 with tanh activations, MSE loss, plain gradient descent
np.random.seed(0)

def init_mlp(layer_sizes):
    """He-style initialisation."""
    weights = []
    biases = []
    for i in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[i]
        W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / fan_in)
        b = np.zeros(layer_sizes[i+1])
        weights.append(W)
        biases.append(b)
    return weights, biases

def forward(X, weights, biases):
    """Forward pass; returns final output and a list of (pre-activation, activation) per layer."""
    activations = [X]
    pre_activations = []
    a = X
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = a @ W + b
        pre_activations.append(z)
        if i < len(weights) - 1:
            a = np.tanh(z)
        else:
            a = z  # linear output
        activations.append(a)
    return a.squeeze(), pre_activations, activations

def loss_and_grads(X, y, weights, biases):
    """MSE loss and gradients via backprop."""
    out, pre_activations, activations = forward(X, weights, biases)
    diff = (out - y)
    loss = 0.5 * np.mean(diff ** 2)
    # Backprop
    grad_W = [None] * len(weights)
    grad_b = [None] * len(biases)
    # Output layer
    delta = diff.reshape(-1, 1) / len(y)  # shape (N, 1)
    for i in reversed(range(len(weights))):
        a_prev = activations[i]  # input to this layer
        grad_W[i] = a_prev.T @ delta
        grad_b[i] = delta.sum(axis=0)
        if i > 0:
            delta = (delta @ weights[i].T) * (1 - np.tanh(pre_activations[i-1]) ** 2)
    return loss, grad_W, grad_b

layer_sizes = [2, 8, 8, 1]
weights, biases = init_mlp(layer_sizes)

lr = 0.05
n_epochs = 20000
losses = []

start = time.time()
for epoch in range(n_epochs):
    loss, grad_W, grad_b = loss_and_grads(X_train, y_train, weights, biases)
    losses.append(loss)
    for i in range(len(weights)):
        weights[i] -= lr * grad_W[i]
        biases[i]  -= lr * grad_b[i]
    if (epoch + 1) % 5000 == 0:
        print(f"  Epoch {epoch+1:5d}: loss = {loss:.6f}")

mlp_train_time = time.time() - start
print(f"\nMLP training time: {mlp_train_time:.2f}s ({n_epochs} epochs)")
print(f"Final loss: {losses[-1]:.6f}")

# Evaluate MLP predictions at training points
mlp_predictions, _, _ = forward(X_train, weights, biases)
print(f"\nMLP outputs at training points:")
for (a, b), y_true, y_pred in zip(X_train, y_train, mlp_predictions):
    print(f"  ({a/L:.2f}*L, {b/L:.2f}*L): true = {y_true:+.1f}, mlp = {y_pred:+.4f}")

# =====================================================================
# Part 3: Visualisation — compare the two decision boundaries
# =====================================================================

print("\n" + "=" * 60)
print("Part 3: Visualisation")
print("=" * 60)

# Grid of evaluation points
nv = 200
av = np.linspace(0, L, nv)
bv = np.linspace(0, L, nv)
AV, BV = np.meshgrid(av, bv, indexing='ij')

# Framework prediction: section phi on the double-Mobius bundle
PHI_framework = phi(AV, BV)

# MLP prediction
grid_flat = np.stack([AV.flatten(), BV.flatten()], axis=1)
mlp_out, _, _ = forward(grid_flat, weights, biases)
PHI_mlp = mlp_out.reshape(AV.shape)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

for ax, PHI, title in zip(
    axes,
    [PHI_framework, PHI_mlp],
    ["Framework: closed-form section (double-Möbius bundle)",
     "MLP: 2-8-8-1, 20k gradient steps"]
):
    # Sign-coloured fill
    ax.contourf(AV, BV, np.sign(PHI), levels=[-1.5, 0, 1.5],
                colors=['#a8c5e0', '#e0bca8'], alpha=0.6)
    # Zero-set (decision boundary)
    ax.contour(AV, BV, PHI, levels=[0], colors='k', linewidths=1.5)
    # Data points
    for (a, b), y in zip(X_train, y_train):
        ax.scatter([a], [b], c=('red' if y > 0 else 'blue'),
                   s=200, edgecolors='k', linewidths=1.5, zorder=5)
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(r'$\beta$')
    ax.set_xticks([0, L/4, L/2, 3*L/4, L])
    ax.set_xticklabels(['$0$', '$L/4$', '$L/2$', '$3L/4$', '$L$'])
    ax.set_yticks([0, L/4, L/2, 3*L/4, L])
    ax.set_yticklabels(['$0$', '$L/4$', '$L/2$', '$3L/4$', '$L$'])
    ax.set_title(title)

plt.tight_layout()
plt.savefig('torus_xor_comparison.pdf', dpi=150, bbox_inches='tight')
plt.savefig('torus_xor_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print("Saved comparison plot: torus_xor_comparison.pdf and .png")

# Also a convergence plot
fig, ax = plt.subplots(1, 1, figsize=(6, 4))
ax.semilogy(losses, color='steelblue')
ax.set_xlabel('Gradient descent epoch')
ax.set_ylabel('MSE loss')
ax.set_title('MLP training loss on XOR (log scale)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mlp_loss.pdf', dpi=150, bbox_inches='tight')
plt.savefig('mlp_loss.png', dpi=150, bbox_inches='tight')
plt.close()

print("Saved MLP loss curve: mlp_loss.pdf")

# =====================================================================
# Part 4: Quantitative comparison
# =====================================================================

print("\n" + "=" * 60)
print("Part 4: Summary of quantitative comparison")
print("=" * 60)

# Framework: closed form, no training
print(f"Framework section: phi(alpha,beta) = 2*cos(pi*alpha/L)*cos(pi*beta/L)")
print(f"  Construction:    closed form (no iteration)")
print(f"  Construction time: O(1) — direct from §10 derivation")
print(f"  Matter energy:   {E_numerical:.6f} (numerical) vs {E_analytical:.6f} (analytical)")
print(f"  Relative error:  {abs(E_numerical - E_analytical) / E_analytical:.2e}")
print(f"  Decision boundary: exact cross {{alpha = L/2}} ∪ {{beta = L/2}}")

print(f"\nMLP: 2-8-8-1, tanh, MSE, gradient descent")
print(f"  Training:        {n_epochs} epochs")
print(f"  Training time:   {mlp_train_time:.2f}s")
print(f"  Final MSE loss:  {losses[-1]:.6f}")
print(f"  Final outputs:   {mlp_predictions}")

# Measure the deviation of MLP boundary from the cross
# At sampled points on each branch of the cross, evaluate MLP — should be ≈ 0
print(f"\nMLP value sampled along the framework's predicted cross:")
test_pts = []
for v in np.linspace(0.1, 0.9, 9):
    test_pts.append([L/2, v*L])
    test_pts.append([v*L, L/2])
test_pts = np.array(test_pts)
mlp_on_cross, _, _ = forward(test_pts, weights, biases)
print(f"  Max |MLP| on the cross: {np.max(np.abs(mlp_on_cross)):.4f}")
print(f"  Mean |MLP| on the cross: {np.mean(np.abs(mlp_on_cross)):.4f}")
print(f"  (Smaller is better; framework prediction is exactly 0 on the cross.)")
