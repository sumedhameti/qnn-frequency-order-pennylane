"""The 13 benchmark tasks from Ayush Singhal's quantum-manifold-optimization, as a registry.

Task sizes, datasets, targets, step counts and shot settings are copied from run_all_parallel.py
(commit 7990ccd), and the cost functions and accuracy from src/training.py and src/metrics.py (MIT
License, Copyright (c) 2026 Ayush Singhal; see LICENSE-quantum-manifold-optimization). His optimizer
and manifold code is not ported: `train` runs plain PennyLane GD or Adam with his learning rates.

    task = build_task("vqe_heis_ring", seed=0)
    result = train(task, "Adam")          # result["losses"], result["params"]
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from . import circuits as C

# Learning rates used for GD and Adam in run_all_parallel.OPTIMIZERS.
LEARNING_RATES = {"GD": 0.1, "Adam": 0.05}


@dataclass
class TaskSpec:
    label: str
    kind: str                      # "regression", "classification" or "vqe"
    n_qubits: int
    n_layers: int
    n_steps: int
    build: Callable                # (spec, seed, shots) -> Task
    fixed_shots: Optional[int] = None   # sk / xxz hardcode 1000 shots as part of the task


@dataclass
class Task:
    name: str
    spec: TaskSpec
    shots: Optional[int]
    circuit: Callable
    params: pnp.ndarray            # initial parameters for this seed
    cost: Callable                 # params -> scalar loss
    x: Optional[list] = None
    y: Optional[list] = None
    hamiltonian: Optional[qml.Hamiltonian] = None
    extra: dict = field(default_factory=dict)

    @property
    def n_steps(self):
        return self.spec.n_steps

    def ground_energy(self):
        """Exact ground-state energy of a VQE task's Hamiltonian (dense diagonalisation)."""
        return C.exact_ground_energy_from_h(self.hamiltonian)

    def accuracy(self, params):
        """Sign accuracy of a classification task on its training set."""
        preds = np.sign([float(self.circuit(params, xi)) for xi in self.x])
        return float(np.mean(preds == np.asarray([float(yi) for yi in self.y])))


# ------------------------------------------------------------------ costs
def mse_cost(circuit, x_train, y_train):
    def cost(params):
        total = pnp.array(0.0)
        for x, y in zip(x_train, y_train):
            total = total + (circuit(params, x) - y) ** 2
        return total / len(x_train)
    return cost


def hinge_cost(circuit, x_train, y_train):
    """Squared hinge loss for labels in {-1, +1}."""
    def cost(params):
        total = pnp.array(0.0)
        for x, y in zip(x_train, y_train):
            total = total + (1.0 - y * circuit(params, x)) ** 2
        return total / len(x_train)
    return cost


def _const(values):
    return [pnp.array(v, requires_grad=False) for v in values]


# ----------------------------------------------------------------- builders
def _regression(make_data, circuit_factory):
    def build(name, spec, seed, shots):
        x, y = make_data()
        circuit = circuit_factory(spec.n_qubits, spec.n_layers, shots=shots)
        x, y = _const(x), _const(y)
        return Task(name, spec, shots, circuit,
                    C.init_params_regression(spec.n_qubits, spec.n_layers, seed),
                    mse_cost(circuit, x, y), x=x, y=y)
    return build


def _classification(noise, n_data=100):
    def build(name, spec, seed, shots):
        from sklearn.datasets import make_moons
        from sklearn.preprocessing import MinMaxScaler
        X, y = make_moons(n_samples=n_data, noise=noise, random_state=42)
        X = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X)
        x, y = _const(X), _const((2 * y - 1).astype(float))
        circuit = C.make_classification_circuit(spec.n_qubits, spec.n_layers, shots=shots)
        return Task(name, spec, shots, circuit,
                    C.init_params_regression(spec.n_qubits, spec.n_layers, seed),
                    hinge_cost(circuit, x, y), x=x, y=y)
    return build


def _vqe(make_h):
    def build(name, spec, seed, shots):
        H = make_h(spec.n_qubits)
        circuit, H = C.make_vqe_circuit(spec.n_qubits, spec.n_layers, hamiltonian=H, shots=shots)
        return Task(name, spec, shots, circuit,
                    C.init_params_vqe(spec.n_qubits, spec.n_layers, seed), circuit, hamiltonian=H)
    return build


def _fit1d_data():
    x = np.linspace(-np.pi, np.pi, 20)
    return x, np.sin(x)


def _fit2d_data():
    g = np.linspace(-1, 1, 8)
    x1, x2 = np.meshgrid(g, g)
    x = np.stack([x1.ravel(), x2.ravel()], axis=1)
    return x, 0.5 * (x[:, 0] ** 2 + x[:, 1] ** 2)


def _multifreq1d_data():
    x = np.linspace(-np.pi, np.pi, 30)
    return x, np.sin(x) + 0.4 * np.sin(5 * x) + 0.2 * np.sin(13 * x)


def _high_periodic_data():
    x = np.linspace(-3 * np.pi, 3 * np.pi, 60)
    return x, np.sin(7.0 * x)


_fit1d = C.make_regression_circuit_1d
_fit2d = C.make_regression_circuit_2d

TASKS = {
    # Tier 0
    "fit1d": TaskSpec("1D-sin", "regression", 2, 4, 100, _regression(_fit1d_data, _fit1d)),
    "fit2d": TaskSpec("2D-quad", "regression", 2, 4, 100, _regression(_fit2d_data, _fit2d)),
    "vqe": TaskSpec("VQE-TFIM-11q", "vqe", 11, 4, 150,
                    _vqe(lambda n: C.make_ising_hamiltonian(n, J=1.0, h=1.0))),
    "cls": TaskSpec("Cls-moons-easy", "classification", 2, 4, 100, _classification(0.15)),
    # Tier 1
    "vqe_stokes": TaskSpec("VQE-Stokes-6q", "vqe", 6, 6, 100, _vqe(C.make_stokes_hamiltonian)),
    "vqe_heis_ring": TaskSpec("VQE-Heis-ring-4q", "vqe", 4, 4, 100,
                              _vqe(lambda n: C.make_heisenberg_ring_hamiltonian(n, J=1.0, periodic=True))),
    "fit_multifreq1d": TaskSpec("1D-multifreq", "regression", 2, 4, 100,
                                _regression(_multifreq1d_data, _fit1d)),
    "cls_moons_hard": TaskSpec("Cls-moons-hard", "classification", 2, 4, 100, _classification(0.40)),
    # Phase 1 (manifold_torus tier)
    "vqe_stokes_overparam_long": TaskSpec("VQE-Stokes-overparam-8q", "vqe", 8, 8, 300,
                                          _vqe(C.make_stokes_hamiltonian)),
    "fit_high_periodic": TaskSpec("1D-high-periodic", "regression", 2, 4, 200,
                                  _regression(_high_periodic_data, _fit1d)),
    "vqe_sk_spinglass": TaskSpec("VQE-SK-spinglass-6q", "vqe", 6, 4, 150,
                                 _vqe(lambda n: C.make_sk_hamiltonian(n, seed=42)), fixed_shots=1000),
    "vqe_xxz": TaskSpec("VQE-XXZ-chain-8q", "vqe", 8, 4, 150,
                        _vqe(lambda n: C.make_xxz_hamiltonian(n, delta=1.0)), fixed_shots=1000),
    # Phase 2 (manifold_sphere tier)
    "vqe_overparam_heis": TaskSpec("VQE-Heis-overparam-4q8L", "vqe", 4, 8, 150,
                                   _vqe(lambda n: C.make_heisenberg_ring_hamiltonian(n, J=1.0, periodic=True))),
}


def build_task(name, seed=0, shots=None):
    """Build a task for one initialisation seed. shots=None or 0 is analytic, except for the two
    tasks that fix their own shot count (vqe_sk_spinglass, vqe_xxz), as in the original runner."""
    spec = TASKS[name]
    shots = spec.fixed_shots if spec.fixed_shots else (shots or None)
    return spec.build(name, spec, seed, shots)


def train(task, opt="Adam", lr=None, n_steps=None, callback=None):
    """Plain PennyLane GD / Adam. Returns losses (one per step, before the update) and final params."""
    lr = LEARNING_RATES[opt] if lr is None else lr
    optimizer = (qml.AdamOptimizer if opt == "Adam" else qml.GradientDescentOptimizer)(stepsize=lr)
    params, losses = task.params, []
    for step in range(task.n_steps if n_steps is None else n_steps):
        params, loss = optimizer.step_and_cost(task.cost, params)
        losses.append(float(loss))
        if callback is not None:
            callback(step, losses[-1])
    return {"losses": losses, "params": params}
