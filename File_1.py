import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt

# --- Configuration & Parameters ---
N = 8  # Number of spins
DIMS = 2**N  # Dimension of Hilbert space (256)

# Single-site operators
I_site = np.eye(2)
sz_site = np.array([[1.0, 0.0], [0.0, -1.0]])


def get_site_operator(op, site_idx, num_sites):
    """Constructs a full-space operator acting on a specific site using tensor products."""
    op_list = [I_site] * num_sites
    op_list[site_idx] = op

    # Compute the Kronecker (tensor) product across all sites
    full_op = op_list[0]
    for next_op in op_list[1:]:
        full_op = np.kron(full_op, next_op)
    return full_op


# Precompute full-space sigma_z operators for each site
SZ = [get_site_operator(sz_site, i, N) for i in range(N)]

# Total Magnetization Operator: M = \sum_i \sigma_i^z
M_op = sum(SZ)


def build_hamiltonian(J, h):
    """Assembles the 256x256 Ising Hamiltonian with periodic boundary conditions."""
    H = np.zeros((DIMS, DIMS))

    # Nearest-neighbor interaction term: -J * \sum_i \sigma_i^z \sigma_{i+1}^z
    for i in range(N):
        next_site = (i + 1) % N  # Periodic Boundary Conditions (PBC)
        H -= J * (SZ[i] @ SZ[next_site])

    # External magnetic field term: -h * \sum_i \sigma_i^z
    H -= h * M_op

    return H


# --- 1. Spectrum and Ground State Wavefunction (for J=1, h=0) ---
H_example = build_hamiltonian(J=1.0, h=0.0)
eigenvalues, eigenvectors = la.eigh(H_example)

# Sort eigenvalues and eigenvectors
idx = np.argsort(eigenvalues)
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

E_ground = eigenvalues[0]

# Find all states that are degenerate with the ground state energy (within numerical tolerance)
tol = 1e-9
degenerate_indices = np.where(np.abs(eigenvalues - E_ground) < tol)[0]

print(f"--- Verification Check (J=1, h=0) ---")
print(f"Ground State Energy: {E_ground:.4f}")
print(f"Degeneracy level found: {len(degenerate_indices)}-fold split")

# Reconstruct the symmetric probability distribution across the degenerate ground subspace
probabilities = np.zeros(DIMS)
for g_idx in degenerate_indices:
    probabilities += np.abs(eigenvectors[:, g_idx]) ** 2
probabilities /= len(degenerate_indices)  # Normalize across the subspace

# Print dominant states to terminal
top_indices = np.where(probabilities > 0.01)[0]
print("Dominant basis states in the ground state subspace:")
for idx in top_indices:
    # Convert index to binary string to represent spin configurations (0=Up, 1=Down)
    binary_state = format(idx, f"0{N}b").replace("0", "↑").replace("1", "↓")
    print(
        f"  State |{binary_state}⟩ (Index {idx:3d}): Probability = {probabilities[idx]:.4f}"
    )

# --- 2. Plotting the Spectrum and Probability Distribution ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left plot: Energy Spectrum
ax1.plot(
    eigenvalues,
    "o",
    color="#2ca02c",
    markersize=4,
    label="Eigenvalues",
)
ax1.axhline(E_ground, color="red", linestyle="--", label=f"GS Energy ({E_ground})")
ax1.set_title(f"Full Energy Spectrum (J=1, h=0, N={N})")
ax1.set_xlabel("Eigenstate Index")
ax1.set_ylabel("Energy")
ax1.grid(True, alpha=0.3)
ax1.legend()

# Right plot: Ground State Probability Distribution (Symmetric Fix)
ax2.bar(range(DIMS), probabilities, width=2.0, color="#1f77b4")
ax2.set_title("Ground State Wavefunction Probability Distribution")
ax2.set_xlabel("Basis State Index (Decimal)")
ax2.set_ylabel(r"$|\langle \text{basis} | \psi \rangle|^2$")
ax2.set_xlim(-5, DIMS + 5)
ax2.set_ylim(0, 1.1)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# --- 3. Magnetization Sweeps ---
h_vals = np.linspace(-3, 3, 100)
J_cases = {
    "Ferromagnetic (J=1)": 1.0,
    "Antiferromagnetic (J=-1)": -1.0,
    "No Coupling (J=0)": 0.0,
}

plt.figure(figsize=(10, 6))

for label, J in J_cases.items():
    M_expectations = []

    for h in h_vals:
        H = build_hamiltonian(J, h)
        evals, evecs = la.eigh(H)

        # Ground state is the eigenvector corresponding to the lowest eigenvalue
        gs_idx = np.argmin(evals)
        psi_gs = evecs[:, gs_idx]

        # Compute expectation value: <psi| M |psi> normalized by N
        M_val = np.real(np.conj(psi_gs).T @ M_op @ psi_gs) / N
        M_expectations.append(M_val)

    plt.plot(h_vals, M_expectations, label=label, linewidth=2.5)

plt.title("Ground State Magnetization per Spin vs. External Field $h$")
plt.xlabel("External Field $h$")
plt.ylabel(r"Magnetization per Spin $\langle M \rangle / N$")
plt.axvline(0, color="black", linestyle=":", alpha=0.5)
plt.axhline(0, color="black", linestyle=":", alpha=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()