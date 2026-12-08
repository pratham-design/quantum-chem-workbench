"""
Quantum Chemistry Workbench – H2 and LiH (single point only).
"""

import streamlit as st
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit_nature.units import DistanceUnit

st.set_page_config(page_title="Quantum Chemistry Workbench", layout="wide")
st.title("Quantum Chemistry / Molecular Simulation Workbench")
st.caption("Hybrid VQE for H₂ and LiH")

MOLECULES = {
    "H2": {
        "atom": "H 0.0 0.0 0.0; H 0.0 0.0 {d}",
        "default": 0.74,
        "ae": None,
        "ao": None,
    },
    "LiH": {
        "atom": "Li 0.0 0.0 0.0; H 0.0 0.0 {d}",
        "default": 1.60,
        "ae": 2,
        "ao": 3,
    },
}


def compute(name, distance, maxiter):
    info = MOLECULES[name]
    atom = info["atom"].format(d=distance)

    driver = PySCFDriver(
        atom=atom,
        basis="sto-3g",
        charge=0,
        spin=0,
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()
    nuclear = problem.nuclear_repulsion_energy

    if info["ae"]:
        transformer = ActiveSpaceTransformer(
            num_electrons=info["ae"],
            num_spatial_orbitals=info["ao"],
        )
        problem = transformer.transform(problem)

    hf_energy = float(problem.reference_energy)

    mapper = JordanWignerMapper()
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())

    init_state = HartreeFock(
        problem.num_spatial_orbitals,
        problem.num_particles,
        mapper,
    )
    ansatz = UCCSD(
        problem.num_spatial_orbitals,
        problem.num_particles,
        mapper,
        initial_state=init_state,
    )

    estimator = StatevectorEstimator()
    optimizer = COBYLA(maxiter=maxiter)
    vqe = VQE(estimator, ansatz, optimizer)
    result = vqe.compute_minimum_eigenvalue(qubit_op)

    total_energy = result.eigenvalue.real + nuclear
    return hf_energy, total_energy, qubit_op.num_qubits


col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Settings")
    mol = st.selectbox("Molecule", list(MOLECULES.keys()))
    dist = st.slider("Bond distance (Å)", 0.4, 3.0, MOLECULES[mol]["default"], 0.01)
    iters = st.slider("VQE iterations", 40, 150, 80)
    run = st.button("Run VQE", type="primary")

with col2:
    st.subheader("Results")
    if run:
        with st.spinner("Calculating..."):
            hf, vqe, qubits = compute(mol, dist, iters)
        st.success("Finished")
        st.metric("Qubits", qubits)
        st.metric("Hartree-Fock energy", f"{hf:.6f} Ha")
        st.metric("VQE energy", f"{vqe:.6f} Ha")
        st.metric("Correlation energy", f"{vqe - hf:.6f} Ha")
    else:
        st.info("Select a molecule and click Run VQE")