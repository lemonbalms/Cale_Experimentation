"""Interchange the two cue contexts without changing stem order."""

from experiments.cale import pivot_peach as p
from experiments.cale import pivot_peach_path as path
from experiments.cale import pivot_pear_gpu as pear
from experiments.cale import pivot_plum_gpu as prior
from experiments.cale.causal_stats import check


class Experiment(pear.Experiment):
    masks = p.MASKS

    def late(self, layer, lm, head, t):
        check(head.bias is None, "unbiased vocabulary")
        self.letters = t["b"][0]["x"][:, 40:56:3].to(head.weight.device).long().clone()
        self.rows = head.weight[32:36].detach().clone()
        super().late(layer, lm, head, t)

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        r = refs[0]
        mat = layer.mlp.shared_expert.down_proj.weight
        if not i:
            self.mix = path.mix.parameters(mixer)[0]

        def actual(z):
            return mixer(z[:, None])[:, 0]

        if i % 2:
            previous, letters = self.cache
            check(self.letters.equal(letters), "identical lists across cues")
            self.cache = None
        else:
            previous = None
            saved = {
                k: r[k].clone()
                for k in ("mid", "z", "gate", "routed", "mlp_gain", "write")
            }
            self.cache = ((saved, refs[1]["mid"].clone()), self.letters)
        donors = path.kiwi.donors(self.letters[:, -1])
        routes = {}
        for group, (idx, _, k) in p.CHANNELS.items():
            j = int(k == "db")
            row = path.trace(
                r,
                refs[1]["mid"],
                previous,
                donors,
                mat,
                idx,
                self.mix,
                self.rows[[j, j + 2]],
                actual,
                raw,
                pack,
                prior.g.s.rotate,
                prior.peer,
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
        key="peach",
    )
