"""SuperSafe: safe humanoid whole-body control via constrained reinforcement learning.

* :mod:`supersafe.epigraph`: the epigraph form. Returns of the inner problem, and the
  outer problem (root finding for the budget ``z*``). Plain PyTorch, no simulator.
* :mod:`supersafe.solver`: the interface between the two, and the inner solvers.
* :mod:`supersafe.inner`: the inner solver of the paper, built on the unmodified
  ``supermimic`` package (its world model, replay buffer and training loop).
* :mod:`supersafe.obstacles`: the scenarios (ball, ground stick) and body corridors.
* :mod:`supersafe.deploy`: ONNX export.
"""
