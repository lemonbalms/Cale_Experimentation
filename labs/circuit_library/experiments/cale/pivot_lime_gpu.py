"""Run both counterfactual origins through the untouched final mixer and vocabulary."""

from experiments.cale import pivot_lime as p
from experiments.cale import pivot_lime_path as path
from experiments.cale import pivot_plum_gpu as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_teak_edges import project


def evaluate(ref, ids, grid, pack, logits, initial, state, rotate):
    effects = path.parts(grid)
    clean = ref["mid"]
    check(clean[:, ids].equal(grid[:, 0, :, 2]), "native columns")
    native = state(clean)
    check(logits(native).equal(initial), "host logits")
    host = pack(initial)
    routes = {}
    for group in p.GROUPS:
        selection = p.members(group)
        cols = [ids[k] for k in selection]
        foreign = clean.clone()
        foreign[:, cols] = grid[:, -1, selection, 2]
        switched = state(foreign)
        other = logits(switched)
        scores = {"host": host, "switch": pack(other)}
        controls = {}

        def edge(k, src, dst, controls=controls):
            turns, gram = rotate(src, dst)
            controls[k] = {"gram": gram, **{s: pack(logits(turns[s])) for s in p.NULLS}}

        edge("restore", switched, native)
        for mode, parts in effects.items():
            back = mode == "native"
            mid, origin, target = (
                (clean, native, initial) if back else (foreign, switched, other)
            )
            for term in p.TERMS:
                name = mode + "_" + term
                edited, undo, _ = path.delete(mid, cols, parts[term][:, selection])
                restored = state(undo)
                check(
                    restored.equal(origin) and logits(restored).equal(target),
                    "whole vocabulary undo",
                )
                alternate = state(edited)
                scores[name] = pack(logits(alternate))
                edge(name, origin, alternate)
        routes[group] = {"scores": scores, "controls": controls}
    return {"routes": routes, "vertices": grid.tolist()}


class Experiment(prior.Experiment):
    masks = p.MASKS

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        ids = p.columns(i)
        grid = path.vertices(layer, mixer, refs, ids)
        r = refs[0]
        expert = layer.mlp.shared_expert

        def state(mid):
            projected = project(mid, expert.down_proj.weight)
            return r["z"] + prior.palm.write(
                r["routed"], projected, r["gate"], r["mlp_gain"]
            )

        return evaluate(r, ids, grid, pack, logits, initial, state, prior.g.s.rotate)


if __name__ == "__main__":
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="lime",
    )
