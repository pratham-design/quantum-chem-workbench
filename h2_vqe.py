"""
Working end-to-end H2 VQE example (corrected energy handling).
"""

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit_nature.units import DistanceUnit

from qcworkbench.models import Molecule


def run_h2_vqe():
    print("=" * 60)
    print("H2 Ground State – Hybrid VQE Pipeline")
    print("=" * 60)

    molecule = Molecule(
        xyz="H 0.0 0.0 0.0; H 0.0 0.0 0.74",
        basis="sto-3g",
        charge=0,
        spin=0,
        name="H2",
    )
    print(f"\nMolecule: {molecule.name}")
    print(f"Geometry: {molecule.xyz}")
    print(f"Basis: {molecule.basis}")

    print("\n[1/4] Running Hartree-Fock with PySCF...")
    driver = PySCFDriver(
        atom=molecule.xyz,
        basis=molecule.basis,
        charge=molecule.charge,
        spin=molecule.spin,
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()

    hf_energy = problem.reference_energy
    nuclear_repulsion = problem.nuclear_repulsion_energy
    print(f"Hartree-Fock energy:     {hf_energy:.8f} Ha")
    print(f"Nuclear repulsion:       {nuclear_repulsion:.8f} Ha")

    print("\n[2/4] Mapping fermionic Hamiltonian → qubits...")
    mapper = JordanWignerMapper()
    electronic_op = problem.hamiltonian.second_q_op()
    qubit_op = mapper.map(electronic_op)
    print(f"Number of qubits: {qubit_op.num_qubits}")

    print("\n[3/4] Building UCCSD ansatz...")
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
    print(f"Ansatz parameters: {ansatz.num_parameters}")

    print("\n[4/4] Running VQE...")
    estimator = StatevectorEstimator()
    optimizer = COBYLA(maxiter=200)

    vqe = VQE(estimator, ansatz, optimizer)
    result = vqe.compute_minimum_eigenvalue(qubit_op)

    electronic_energy = result.eigenvalue.real
    total_vqe_energy = electronic_energy + nuclear_repulsion

    print(f"\nElectronic energy (VQE): {electronic_energy:.8f} Ha")
    print(f"Total VQE energy:        {total_vqe_energy:.8f} Ha")
    print(f"HF energy:               {hf_energy:.8f} Ha")
    print(f"Difference (VQE - HF):   {total_vqe_energy - hf_energy:.8f} Ha")

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)

    return total_vqe_energy


if __name__ == "__main__":
    run_h2_vqe()