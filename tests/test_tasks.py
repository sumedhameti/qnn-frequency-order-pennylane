"""Smoke tests for the benchmark tasks ported from quantum-manifold-optimization.

Same checks as that repo's tests/smoke_all_optimizers.py (the trajectory is finite, and an analytic
run's loss does not go up over the first steps), applied to every task with Adam instead of to every
optimizer on one task. Also checks each VQE Hamiltonian against the variational bound.
"""
import numpy as np
import pytest

from src.benchmarks import tasks as T

N_STEPS = 3
LOSS_TOL = 1e-6      # analytic runs: final <= initial + LOSS_TOL, as in smoke_all_optimizers.py

ORIGINAL_TASKS = {
    "fit1d", "fit2d", "vqe", "cls", "vqe_stokes", "vqe_heis_ring", "fit_multifreq1d",
    "cls_moons_hard", "vqe_stokes_overparam_long", "fit_high_periodic", "vqe_sk_spinglass",
    "vqe_xxz", "vqe_overparam_heis",
}


def test_registry_has_all_13_tasks():
    assert set(T.TASKS) == ORIGINAL_TASKS


@pytest.mark.parametrize("name", sorted(T.TASKS))
def test_task_builds_and_trains(name):
    task = T.build_task(name, seed=0)
    spec = task.spec
    assert task.shots == spec.fixed_shots
    assert np.all(np.isfinite(task.params))

    result = T.train(task, "Adam", n_steps=N_STEPS)
    losses = np.array(result["losses"])
    assert losses.shape == (N_STEPS,) and np.all(np.isfinite(losses))
    assert result["params"].shape == task.params.shape
    final = float(task.cost(result["params"]))
    assert np.isfinite(final)
    if task.shots is None:
        assert final <= losses[0] + LOSS_TOL, (losses, final)

    if spec.kind == "vqe":
        e0 = task.ground_energy()
        slack = 0.0 if task.shots is None else 5 * np.abs(task.hamiltonian.terms()[0]).sum() / np.sqrt(task.shots)
        assert min(losses.min(), final) >= e0 - 1e-9 - slack       # variational bound
    if spec.kind == "classification":
        assert set(float(v) for v in task.y) == {-1.0, 1.0}
        assert 0.0 <= task.accuracy(result["params"]) <= 1.0


def test_seed_changes_init_but_not_data():
    a, b = T.build_task("fit1d", seed=0), T.build_task("fit1d", seed=1)
    assert not np.allclose(a.params, b.params)
    np.testing.assert_array_equal(np.array(a.y), np.array(b.y))


def test_shots_flag_applies_except_to_fixed_shot_tasks():
    assert T.build_task("vqe_heis_ring", shots=100).shots == 100
    assert T.build_task("vqe_heis_ring", shots=0).shots is None
    assert T.build_task("vqe_xxz", shots=0).shots == 1000


@pytest.mark.parametrize("name, e0", [("vqe_stokes", -1.0), ("vqe_heis_ring", -8.0)])
def test_known_ground_energies(name, e0):
    # Z0 Z1 has ground energy -1; the 4-site antiferromagnetic Heisenberg ring has -8 J.
    np.testing.assert_allclose(T.build_task(name).ground_energy(), e0, atol=1e-10)
