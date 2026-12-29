"""316/317. Reuse the exact same GPU implementation on two other formats."""

from experiments.cale import pivot_fork_gpu as g

if __name__ == "__main__":
    g.run(**vars(g.r.g.engine.base.cli().parse_args()), key="crossread")
