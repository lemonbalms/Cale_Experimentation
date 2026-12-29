"""Seal the two screening variants on a list set never used for inference tests."""

from experiments.cale import flank_inputs as f
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

TOKENS = {
    280303: (
        "9dae90a0db7edf35a822b729fad71b5d42ef2dffc50a8375679676114bc8f72b",
        "ea859a283fdeae1d60c123b95b4332e96bcbec54f7d200878b72b717f5a6a202",
    ),
    280306: (
        "f6aa401848ef5e053c54afbe347056c122875a03d0d013ef9298405240be896a",
        "4132069f892979cba03ab847ef1408fcb80bbe3e159534353c72db9fc3c3ec29",
    ),
    280307: (
        "ddaee05584cd6077688940aae4d13562eaec4c8824b9c19dd2598ef72f9abc3d",
        "1d00e66ad573fcc844a219b7c63ea3cc45b38cd0f9247f6fc62cc89434778a71",
    ),
    280308: (
        "7330dda9113b81d281bfdde5787a5d4ff4639fb4e2054d00ce8cbe7bde4931a5",
        "4a80a47578b6550dc21c1ec55243dcd062267d2625de4a66936bd28cba41a764",
    ),
    280312: (
        "ad1c0e1d32e9795d4c5ef2c07242c8cdc3ab24ee55c20eb7dba95de9d9a4fdbd",
        "9679b25c64d2a1b4c0d2e17d0da71778c8526d38af6d0604e44361d6b5cf1e75",
    ),
}
SIGNED = {
    "number": "3098183882ba008309d6338d5c5190b675addb6d56f9e211515e9b290406e993",
    "choose": "f3634b8e7bbfabd0846aa670a9c5fcdd038a51f687c1bb0332a1b9724e2bbcc4",
}


def signature(seed, form):
    rows = f.generate(seed, form)
    return {
        "screen_rules": f.RULES,
        "seed": seed,
        "form": form,
        "tokens": TOKENS[seed][f.FORMS.index(form)],
        "rows": lab_plan.digest(rows),
        "sites": lab_plan.digest([f.prior.sites(r) for r in rows]),
        "targets": lab_plan.digest(f.targets(rows)),
    }


class Screening:
    WIDTH = 13

    def __init__(self, form):
        self.form = form
        self.name = "flank-201-" + form
        self.INPUTS = {f.DISCOVERY: TOKENS[f.DISCOVERY][f.FORMS.index(form)]}
        self.SIGNED = {f.DISCOVERY: SIGNED.get(form)}

    def batch_inputs(self, seed, tok):
        rows = f.generate(seed, self.form)
        return rows, *f.encoded(rows, tok)

    def verify(self, folder):
        spec = preflight.read(folder / "rules.json")
        check(
            folder.name == self.name
            and spec == signature(f.DISCOVERY, self.form)
            and lab_plan.digest(spec) == self.SIGNED[f.DISCOVERY],
            "screen changed",
        )
        return f.DISCOVERY


if __name__ == "__main__":
    print("lists", len(f.history()))
    for form in f.FORMS:
        dst = f.ROOT / Screening(form).name
        dst.mkdir(exist_ok=False)
        obj = signature(f.DISCOVERY, form)
        full.dump(dst / "rules.json", obj)
        print(form, lab_plan.digest(obj))
