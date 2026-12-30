"""Read both vocabulary pairs on the same prompts and restore all projection edits."""

from experiments.cale import pivot_lime_path as lime
from experiments.cale import pivot_pear as p
from experiments.cale import pivot_pear_path as path
from experiments.cale import pivot_plum_gpu as prior
from experiments.cale.causal_stats import check


class Experiment(prior.Experiment):
    masks = p.MASKS

    def late(self, layer, lm, head, t):
        self.readers = {}
        for label, idx in (("ca", 32), ("db", 33)):
            reader = head.weight[idx].double() - head.weight[idx + 2].double()
            self.readers[label] = reader / reader.norm()
        super().late(layer, lm, head, t)

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        ids = p.columns(i)
        grid = lime.vertices(layer, mixer, refs, ids)
        effects = lime.parts(grid)
        r = refs[0]
        mat = layer.mlp.shared_expert.down_proj.weight
        if not i:
            self.mix = path.mix.parameters(mixer)[0]

        def actual(z):
            return mixer(z[:, None])[:, 0]

        def score(z):
            return pack(raw(z))

        routes = {}
        for j, (group, (idx, term, k)) in enumerate(p.CHANNELS.items()):
            vals = path.variants(grid, effects, j, term)
            check(vals["host"].equal(r["mid"][:, idx]), "original value")
            row = path.trace(
                vals,
                mat,
                self.readers[k],
                idx,
                r,
                self.mix,
                actual,
                score,
                prior.g.s.rotate,
                prior.palm.write,
                logits,
            )
            check(row["scores"]["host"] == pack(initial), "full model baseline")
            routes[group] = row
        if i == 31:
            check(
                all(
                    x.equal(y)
                    for x, y in zip(
                        self.mix, path.mix.parameters(mixer)[0], strict=True
                    )
                ),
                "same final mixer",
            )
        return {
            "routes": routes,
            "vertices": grid.tolist(),
            "readers": {
                k: prior.pine.fir.oak.fit.digest(v) for k, v in self.readers.items()
            },
        }


if __name__ == "__main__":
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="pear",
    )
