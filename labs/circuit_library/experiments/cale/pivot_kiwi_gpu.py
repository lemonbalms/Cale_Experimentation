"""Read both vocabulary pairs on the same prompts and restore all projection edits."""

from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_kiwi_path as path
from experiments.cale import pivot_pear_gpu as pear
from experiments.cale import pivot_plum_gpu as prior
from experiments.cale.causal_stats import check


class Experiment(pear.Experiment):
    masks = p.MASKS

    def late(self, layer, lm, head, t):
        self.endings = t["b"][0]["x"][:, 55].long().to(head.weight.device)
        self.deltas = {
            key: head.weight[idx + 2].double() - head.weight[idx].double()
            for key, idx in (("ca", 32), ("db", 33))
        }
        super().late(layer, lm, head, t)

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        other = path.donors(self.endings)
        r = refs[0]
        mat = layer.mlp.shared_expert.down_proj.weight
        if not i:
            self.mix = path.mix.parameters(mixer)[0]

        def actual(z):
            return mixer(z[:, None])[:, 0]

        def score(z):
            return pack(raw(z))

        routes = {}
        for group, (idx, _, k) in p.CHANNELS.items():
            row = path.trace(
                refs[1]["mid"][:, idx],
                mat,
                self.deltas[k],
                idx,
                r,
                self.mix,
                other,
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
            "readers": {
                k: prior.pine.fir.oak.fit.digest(v) for k, v in self.readers.items()
            },
        }


if __name__ == "__main__":
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="kiwi",
    )
