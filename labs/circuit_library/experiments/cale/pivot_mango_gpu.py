"""Trace native and higher-precision endpoints of the layer 39 shared write."""

from experiments.cale import pivot_mango as p
from experiments.cale import pivot_mango_path as path
from experiments.cale import pivot_pear_gpu as pear
from experiments.cale import pivot_plum_gpu as prior
from experiments.cale.causal_stats import check


class Experiment(pear.Experiment):
    masks = p.MASKS

    def late(self, layer, lm, head, t):
        check(head.bias is None, "unbiased vocabulary")
        self.rows = head.weight[32:36].detach().clone()
        super().late(layer, lm, head, t)

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        r = refs[0]
        mat = layer.mlp.shared_expert.down_proj.weight
        if not i:
            self.mix = path.mix.parameters(mixer)[0]

        def actual(z):
            return mixer(z[:, None])[:, 0]

        routes = {}
        for group, (idx, _, k) in p.CHANNELS.items():
            j = int(k == "db")
            ids = [32 + j, 34 + j]
            row = path.trace(
                refs[1]["mid"][:, idx],
                mat,
                idx,
                r,
                self.mix,
                self.rows[[j, j + 2]],
                ids,
                actual,
                raw,
                pack,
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
            "readers": {
                k: prior.pine.fir.oak.fit.digest(v) for k, v in self.readers.items()
            },
        }


if __name__ == "__main__":
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="mango",
    )
