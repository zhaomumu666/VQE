import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit.primitives import StatevectorEstimator as Estimator
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
# ====================== SETTINGS ======================
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)
N_QUBITS = 4
LAYER_DEPTHS = [1, 2, 3, 4, 5]
NUM_CIRCUITS = 20  # Updated to 20 (added EHA)
EXP_SAMPLES = 5000
BINS = 75
# ====================== HAMILTONIAN ======================
driver = PySCFDriver(
    atom="H .0 .0 .0; H .0 .0 0.745",
    basis="sto3g",
    charge=0,
    spin=0,
)
molecule = driver.run()
e_nuc_ref = molecule.nuclear_repulsion_energy
fermionic_ham = molecule.hamiltonian.second_q_op()
NUCLEAR_REPULSION = e_nuc_ref
mapper = JordanWignerMapper()
H_qubit = mapper.map(fermionic_ham)
# ====================== GET EXACT REFERENCE ENERGY ======================
from qiskit_algorithms import NumPyMinimumEigensolver
print("\n" + "="*60)
print("CALCULATING EXACT REFERENCE ENERGY FOR YOUR H2 SYSTEM")
print("="*60)
exact_solver = NumPyMinimumEigensolver()
exact_result = exact_solver.compute_minimum_eigenvalue(H_qubit)
exact_e_elec = np.real(exact_result.eigenvalue)
exact_total_energy = exact_e_elec + NUCLEAR_REPULSION
TRUE_H2_ENERGY = exact_total_energy
print(f"Exact electronic energy:   {exact_e_elec:.8f} Ha")
print(f"Nuclear repulsion energy:  {NUCLEAR_REPULSION:.8f} Ha")
print(f"EXACT TOTAL ENERGY:        {exact_total_energy:.8f} Ha")
print("="*60)
print("THIS IS YOUR REAL REFERENCE ENERGY!\n")
# ====================== PARAMETER COUNTING ======================
def parameter_count(circuit_id: int, n_qubits: int, n_layers: int) -> int:
    n, L = n_qubits, n_layers
    count_map = {
        1: 2*n*L, 2: 2*n*L, 3: (3*n-1)*L, 4: (3*n-1)*L, 5: (2*n + n*(n-1))*L,
        6: (2*n + n*(n-1))*L, 7: (3*n-1)*L, 8: (3*n-1)*L, 9: n*L, 10: n*L,
        11: 2*n*L, 12: (3*n-1)*L, 13: (3*n-1)*L, 14: (3*n-1)*L, 15: (3*n-1)*L,
        16: (3*n-1)*L, 17: (3*n-1)*L, 18: 4*n*L, 19: 4*n*L,
        # EHA Circuit 20: 3 per qubit (Ry-Rz-Ry) + 3 per nearest pair (RXX,RYY,RZZ)
        20: (3 * n + 3 * (n - 1)) * L
    }
    return count_map[circuit_id]
# ====================== 20 QUANTUM CIRCUITS (ADDED EHA AS CIRCUIT 20) ======================
def build_circuit(circuit_id: int, n_qubits: int, n_layers: int) -> QuantumCircuit:
    n_params = parameter_count(circuit_id, n_qubits, n_layers)
    params = ParameterVector("θ", n_params)
    qc = QuantumCircuit(n_qubits)
    p = 0
    def get_param():
        nonlocal p
        val = params[p]
        p += 1
        return val
    for _ in range(n_layers):
        n = n_qubits
        if circuit_id == 1:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
        elif circuit_id == 2:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.cx(i, i+1)
        elif circuit_id == 3:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.cx(i, i+1)
                qc.rz(get_param(), i+1)
        elif circuit_id == 4:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.crx(get_param(), i, i+1)
        elif circuit_id == 5:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        qc.crz(get_param(), i, j)
        elif circuit_id == 6:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        qc.crx(get_param(), i, j)
        elif circuit_id == 7:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.cx(i, i+1)
                qc.rz(get_param(), i)
        elif circuit_id == 8:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1, 0, -1):
                qc.cx(i, i-1)
                qc.rx(get_param(), i)
        elif circuit_id == 9:
            for i in range(n):
                qc.h(i)
            for i in range(n-1):
                qc.cx(i, i+1)
            for i in range(n):
                qc.rx(get_param(), i)
        elif circuit_id == 10:
            for i in range(n):
                qc.ry(get_param(), i)
            for i in range(n-1):
                qc.cz(i, i+1)
        elif circuit_id == 11:
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.cz(i, i+1)
        elif circuit_id == 12:
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.cz(i, i+1)
                qc.rz(get_param(), i+1)
        elif circuit_id == 13:
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.crz(get_param(), i, i+1)
        elif circuit_id == 14:
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.crx(get_param(), i, i+1)
        elif circuit_id == 15:
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n):
                qc.cx(i, (i+1) % n)
            for i in range(n-1):
                qc.ry(get_param(), i)
        elif circuit_id == 16:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.crz(get_param(), i, i+1)
        elif circuit_id == 17:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
            for i in range(n-1):
                qc.crx(get_param(), i, i+1)
        elif circuit_id == 18:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
                qc.rx(get_param(), i)
            for i in range(n):
                qc.crz(get_param(), i, (i+1) % n)
        elif circuit_id == 19:
            for i in range(n):
                qc.rx(get_param(), i)
                qc.rz(get_param(), i)
                qc.rx(get_param(), i)
            for i in range(n):
                qc.crx(get_param(), i, (i+1) % n)
        # ====================== EHA CIRCUIT 20 (FROM THE PAPER) ======================
        elif circuit_id == 20:
            # 1. Single-qubit rotation layer: Ry - Rz - Ry (hardware-efficient)
            for i in range(n):
                qc.ry(get_param(), i)
                qc.rz(get_param(), i)
                qc.ry(get_param(), i)
            # 2. Variational entangling layer: Nearest-neighbor RXX + RYY + RZZ (EHA core)
            for i in range(n-1):
                qc.rxx(get_param(), i, i+1)
                qc.ryy(get_param(), i, i+1)
                qc.rzz(get_param(), i, i+1)
    return qc
# ====================== KL DIVERGENCE ======================
from scipy.integrate import quad
def haar_density(F, N):
    return (N - 1) * (1 - F) ** (N - 2)
def haar_bin_probs_numerical(n_qubits, n_bins):
    N = 2 ** n_qubits
    edges = np.linspace(0, 1, n_bins + 1)
    probs = []
    for i in range(n_bins):
        area, _ = quad(haar_density, edges[i], edges[i+1], args=(N,))
        probs.append(area)
    return np.array(probs) / np.sum(probs)
def kl_div_discrete(p, q):
    mask = p > 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))
def compute_kl(cid, layers):
    qc = build_circuit(cid, N_QUBITS, layers)
    n_p = parameter_count(cid, N_QUBITS, layers)
    fids = []
    for _ in range(EXP_SAMPLES):
        t1 = np.random.uniform(0, 2 * np.pi, n_p)
        t2 = np.random.uniform(0, 2 * np.pi, n_p)
        psi1 = Statevector.from_instruction(qc.assign_parameters(t1))
        psi2 = Statevector.from_instruction(qc.assign_parameters(t2))
        fids.append(state_fidelity(psi1, psi2))
    freq, edges = np.histogram(fids, bins=BINS, range=(0, 1), density=False)
    empirical_probs = freq / freq.sum()
    haar_ref = haar_bin_probs_numerical(N_QUBITS, BINS)
    expr = kl_div_discrete(empirical_probs, haar_ref)
    return expr
# ====================== QISKIT VQE ======================
estimator = Estimator()
def run_vqe(cid, layers):
    ansatz = build_circuit(cid, N_QUBITS, layers)
    n_param = parameter_count(cid, N_QUBITS, layers)
    init_pt = np.random.uniform(0, 2 * np.pi, n_param)
    vqe = VQE(estimator=estimator, ansatz=ansatz, optimizer=optimizer, initial_point=init_pt)
    result = vqe.compute_minimum_eigenvalue(operator=H_qubit)
    e_elec = np.real(result.eigenvalue)
    total = e_elec + NUCLEAR_REPULSION
    return round(total, 6)

# ====================== MAIN FUNCTION ======================
def main(optimizer_name="COBYLA", maxiter=300, fname_suffix=""):
    print(f"✅ Running H2 VQE + Expressibility Analysis (Optimizer: {optimizer_name}, Maxiter: {maxiter})...")
    global optimizer
    if optimizer_name == "COBYLA":
        optimizer = COBYLA(maxiter=maxiter)
    elif optimizer_name == "L-BFGS-B":
        from qiskit_algorithms.optimizers import L_BFGS_B
        optimizer = L_BFGS_B(maxiter=maxiter)
    elif optimizer_name == "SLSQP":
        from qiskit_algorithms.optimizers import SLSQP
        optimizer = SLSQP(maxiter=maxiter)
    elif optimizer_name == "Nelder-Mead":
        from qiskit_algorithms.optimizers import Nelder_Mead
        optimizer = Nelder_Mead(maxiter=maxiter)
    # Calculate KL divergence
    kl_results = {L: {} for L in LAYER_DEPTHS}
    for L in LAYER_DEPTHS:
        print(f"Calculating KL for Layer {L}...")
        for cid in range(1, NUM_CIRCUITS+1):
            kl_results[L][cid] = round(compute_kl(cid, L), 4)
    # Calculate VQE energies
    eng_results = {L: {} for L in LAYER_DEPTHS}
    for L in LAYER_DEPTHS:
        print(f"Running VQE for Layer {L}...")
        for cid in range(1, NUM_CIRCUITS+1):
            eng_results[L][cid] = run_vqe(cid, L)
            print(f"Circuit {cid:2d} | Energy: {eng_results[L][cid]:.6f}")
    # Generate all plots
    
if __name__ == "__main__":
    main(optimizer_name="COBYLA", maxiter=300, fname_suffix="_with_EHA20")