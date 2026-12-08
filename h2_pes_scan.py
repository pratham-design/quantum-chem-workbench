"""
H2 potential energy surface scan.
Computes HF and VQE energies at multiple bond lengths.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit_nature.units import DistanceUnit


def compute_energy_at_distance(distance: float):
    """Return (hf_energy, vqe_energy) for a given H-H distance in Angstrom."""
    atom = f"H 0.0 0.0 0.0; H 0.0 0.0 {distance}"

    driver = PySCFDriver(
        atom=atom,
        basis="sto-3g",
        charge=0,
        spin=0,
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()

    hf_energy = problem.reference_energy
    nuclear_repulsion = problem.nuclear_repulsion_energy

    mapper = JordanWignerMapper()
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())

    hf_state = HartreeFock(
        problem.num_spatial_orbitals,
        problem.num_particles,
        mapper,
    )
    ansatz = UCCSD(
        problem.num_spatial_orbitals,
        problem.num_particles,
        mapper,
        initial_state=hf_state,
    )

    estimator = StatevectorEstimator()
    optimizer = COBYLA(maxiter=150)
    vqe = VQE(estimator, ansatz, optimizer)
    result = vqe.compute_minimum_eigenvalue(qubit_op)

    electronic_energy = result.eigenvalue.real
    vqe_energy = electronic_energy + nuclear_repulsion

    return hf_energy, vqe_energy


def main():
    print("Scanning H2 potential energy surface...")
    distances = np.linspace(0.4, 2.5, 12)  # Angstrom
    hf_energies = []
    vqe_energies = []

    for i, d in enumerate(distances):
        print(f"  [{i+1}/{len(distances)}] Distance = {d:.3f} Å")
        hf, vqe = compute_energy_at_distance(d)
        hf_energies.append(hf)
        vqe_energies.append(vqe)
        print(f"       HF = {hf:.6f}  |  VQE = {vqe:.6f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(distances, hf_energies, "o-", label="Hartree-Fock")
    plt.plot(distances, vqe_energies, "s-", label="VQE (UCCSD)")
    plt.xlabel("H–H distance (Å)")
    plt.ylabel("Energy (Ha)")
    plt.title("H₂ Potential Energy Surface (STO-3G)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("h2_pes.png", dpi=150)
    print("\nPlot saved as h2_pes.png")
    plt.show()


if __name__ == "__main__":
    main()