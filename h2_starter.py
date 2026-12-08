"""Example: H2 ground state with the workbench (starter)."""

from qcworkbench.models import Molecule, VQEResult


def main():
    # Simple H2 geometry (Angstrom)
    h2 = Molecule(
        xyz="H 0 0 0; H 0 0 0.74",
        basis="sto-3g",
        charge=0,
        spin=0,
        name="H2",
    )

    print("Molecule:", h2)
    print("\nThis is a starter. Next steps:")
    print("1. Complete ClassicalPreprocessor.build_molecule() with real XYZ parsing")
    print("2. Connect Qiskit Nature to generate the qubit Hamiltonian")
    print("3. Implement a real LocalSimulatorBackend using Estimator")
    print("4. Wire everything together in a high-level run_vqe() function")


if __name__ == "__main__":
    main()
