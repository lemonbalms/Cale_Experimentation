"""Matched natural Korean phrasings with the same answer and visible list."""

from experiments.cale import causal_gridfit as grid
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

FRAMES = (
    "목록의 오른쪽{} 1번째",
    "목록의 오른쪽{} 첫 번째",
    "오른쪽{} 첫째에 해당하는",
    "목록을 오른쪽{} 읽을 때 처음 나오는",
    "목록의 오른쪽{} 세었을 때 첫 번째",
    "아래 목록에서 오른쪽{} 첫 자리에 있는",
)
ENDINGS = ("숫자를 찾으세요.", "수를 골라 주세요.")
PARTICLES = ("에서", "부터")
render = grid.project.fit.factor.render
FIELDS = ("list", "options", "block", "panel", "gold", "letter", "letters", "k", "left")


ALL = tuple(range(len(FRAMES)))


def make(seed, frames=ALL):
    data = grid.fresh(seed)
    rows = []
    for b in range(48):
        for j in frames:
            for e, end in enumerate(ENDINGS):
                for s, t in enumerate(PARTICLES):
                    r = data[b * 16 + 8 * e + 4 * s]
                    lines = r["question"].splitlines()
                    check(
                        len(lines) == 3
                        and r["k"] == 1
                        and not r["left"]
                        and r["options"][r["gold"]] == r["list"][-1],
                        "wrong task",
                    )
                    question = FRAMES[j].format(t) + " " + end
                    if j == 0:
                        check(lines[1] == question, "anchor wording")
                    rows.append(
                        r
                        | {
                            "id": f"phrase-{seed}-{b}-{j}-{e}-{s}",
                            "frame": j,
                            "ending": e,
                            "question": "\n".join([lines[0], question, lines[2]]),
                        }
                    )
    return rows


def verify_pair(z, u, v, tok):
    first, second = z
    check(
        (u["suffix"], v["suffix"]) == (0, 1)
        and all(u[k] == v[k] for k in (*FIELDS, "frame", "ending")),
        "unpaired",
    )
    idx = [j for j, (a, b) in enumerate(zip(first, second, strict=True)) if a != b]
    n = len(first)
    check(len(idx) == 1 and idx[0] < n - 56, "more than one changed token")
    check(tuple(tok.decode([seq[idx[0]]]) for seq in z) == PARTICLES, "particle token")
    tail = render(u).rsplit("\n", 3)
    check(
        tok.decode(first[n - 56 : n - 37]) == tail[-3] + "\n"
        and tok.decode(first[n - 37 : n - 13]).rstrip() == tail[-2],
        "list or options shifted",
    )
    return [idx[0], n - 56, n - 13, n]


def encode(rows, tok):
    values = []
    sites = []
    for j in range(0, len(rows), 2):
        u, v = rows[j : j + 2]
        z = [
            tok.apply_chat_template(
                [{"role": "user", "content": render(r)}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="off",
                return_dict=False,
            )
            for r in (u, v)
        ]
        sites.append(verify_pair(z, u, v, tok))
        values.extend(z)
    return values, sites


def fingerprint(rows, tok):
    values, sites = encode(rows, tok)
    return {
        "prompts": lab_plan.digest([render(r) for r in rows]),
        "ids": lab_plan.digest(values),
        "sites": lab_plan.digest(sites),
    }
