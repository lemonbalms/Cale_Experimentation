"""Semantic routing, mask registration and cross-architecture row transplantation."""

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from experiments.cale import cross_masks, full, lab_router, preflight, protocol
from experiments.cale import replication as rep
from experiments.cale import study_plan as plan

QUERIES = {
    "math": [
        "What is the sum of 38 and 12 minus 5?",
        "What remains after dividing 71 by 11?",
        "십이 더하기 삼은 얼마야?",
        "육십을 칠로 나눈 나머지를 말해 줘.",
    ],
    "capital": [
        "Name the capital city of Australia.",
        "Which nation has its government in Paris?",
        "일본의 수도가 어디야?",
        "오타와는 어느 나라 수도야?",
    ],
    "sort": [
        "Arrange the numbers from low to high.",
        "Put the smallest value first and the largest last.",
        "팔, 삼, 일을 작은 순서로 정렬해.",
        "낮은 수부터 높은 수까지 나열해 줘.",
    ],
    "logic": [
        "Len is shorter than Lou. Who is taller?",
        "Order Tim, John and Tom by height.",
        "민수보다 영희가 크면 누가 더 작아?",
        "두 사람 중 키가 가장 큰 사람은 누구야?",
    ],
    "code": [
        "Predict what this Python expression prints.",
        "Which item is selected by list indexing in Python?",
        "파이썬에서 이 코드의 실행 결과는 뭐야?",
        "리스트에서 음수 인덱스를 쓰면 출력값이 뭘까?",
    ],
    "parity": [
        "Pick an even number among 1, 2 and 3.",
        "Which one is divisible by two?",
        "짝수를 골라 줘.",
        "오와 육 중 이로 나누어 떨어지는 숫자는?",
    ],
    "packed": [
        "Help me write a letter.",
        "Make some tea.",
        "창문을 닫아 줘.",
        "안녕 반가워.",
    ],
}


class Registry:
    """Publish a complete immutable snapshot after validation. In-flight users retain the old buffer."""

    def __init__(self, root):
        self.root = root
        self.meta = preflight.read(root / "maps.json")
        self.allowed = frozenset({"packed"})
        self.current = (None, None)
        self.lock = threading.RLock()

    def register(self, key):
        if key not in plan.DOMAINS:
            raise ValueError("unknown circuit")
        self.read(key)
        with self.lock:
            self.allowed = self.allowed | {key}

    def refresh(self):
        """Admit known domains from the sealed development policy as one snapshot."""
        policy = preflight.read(self.root / "policy.json")
        signature = plan.lab.digest([self.meta, plan.read_panel(self.root, "dev")])
        if policy["plan"] != signature or set(policy["routes"]) != set(plan.DOMAINS):
            raise ValueError("policy mismatch")
        self.read("packed")
        active = {"packed"}
        for key, route in policy["routes"].items():
            if route == key:
                self.read(key)
                active.add(key)
            elif route != "packed":
                raise ValueError("invalid policy")
        with self.lock:
            added = active.difference(self.allowed)
            self.allowed = frozenset(active)
            self.current = (None, None)
            return sorted(added)

    def read(self, key):
        if key not in (*plan.DOMAINS, "packed"):
            raise ValueError("unknown circuit")
        data = (self.root / "maps" / (key + ".bits")).read_bytes()
        if rep.sha(data) != self.meta[key]["sha"]:
            raise ValueError("modified mask")
        m = cross_masks.unpack(data, protocol.SHAPE)
        if int(m.sum()) != self.meta[key]["kept"]:
            raise ValueError("invalid budget")
        m.flags.writeable = False
        return m

    def activate(self, key):
        with self.lock:
            if key not in self.allowed:
                key = "packed"
            if key != self.current[0]:
                candidate = self.read(key)
                self.current = (key, candidate)
            return self.current


EXAMPLES = {
    "math": [
        "Add the figures and subtract a number",
        "Compute a modulus or product",
        "숫자의 덧셈과 뺄셈을 계산해",
        "곱셈 나눗셈과 나머지를 구해",
    ],
    "capital": [
        "Which place is the seat of government of this state?",
        "어느 국가의 수도인지 찾아줘",
        "수도 도시의 이름을 알려줘",
    ],
    "sort": [
        "Sort the sequence of integers by increasing value",
        "Rearrange a numeric list in descending order",
        "숫자들을 크기 순서대로 배열해 줘",
        "오름차순이나 내림차순으로 정렬",
    ],
    "logic": [
        "Compare people's heights and infer their relative positions",
        "누가 누구보다 키가 큰지 추론해 줘",
        "가장 작은 사람과 두 번째로 큰 사람을 비교해",
    ],
    "code": [
        "Python code output for a slice of an array",
        "파이썬 배열의 인덱스와 코드 실행값",
        "파이썬 프로그램의 출력 예측",
    ],
    "parity": [
        "Which integer has even parity?",
        "Determine which number is a multiple of 2",
        "홀수 짝수 구분하기",
        "2로 나누어지는 짝수는 어떤 숫자야?",
    ],
}
CHECK = {
    "math": [
        "Evaluate 26 plus 72, less 22.",
        "Give the result of 9 multiplied by 21.",
        "이십 빼기 열둘은 얼마지?",
        "삼십칠을 다섯으로 나누면 얼마가 남지?",
    ],
    "capital": [
        "Can you tell me the capital of Italy?",
        "Canberra belongs to what country?",
        "핀란드의 수도 이름은?",
        "마드리드는 어디의 수도지?",
    ],
    "sort": [
        "Rank 6, 1 and 4 in ascending sequence.",
        "Reorder these figures largest first.",
        "9, 2, 5를 순서대로 늘어놓아.",
        "세 수를 내림차순으로 바꿔 줘.",
    ],
    "logic": [
        "Is Jill tallest if Jack towers over Jill?",
        "Who comes second if Sue is shorter than Angela but taller than Mia?",
        "철수가 수진보다 작아. 둘 중 누가 더 커?",
        "세 친구의 키를 비교해서 두 번째를 알려줘.",
    ],
    "code": [
        "What value would print(x[-3]) display?",
        "Show the output of this Python snippet.",
        "이 파이썬 문장을 실행하면 뭐가 찍혀?",
        "배열을 뒤집는 슬라이스 결과가 뭔데?",
    ],
    "parity": [
        "Which value is not odd?",
        "Identify the even integer in the series.",
        "일곱과 여덟 중에 짝수인 것은?",
        "나열된 수에서 이의 배수를 뽑아 줘.",
    ],
    "packed": [
        "Show me my calendar.",
        "Where do I buy a sandwich?",
        "오늘 날씨 어때?",
        "노래 틀어 줄래?",
    ],
}


class Semantic:
    def __init__(self, root):
        loc = root / "assets/e5"
        self.tok = AutoTokenizer.from_pretrained(loc, local_files_only=True)
        self.net = AutoModel.from_pretrained(loc, local_files_only=True).eval()
        refs = plan.read_panel(root, "practice")
        self.vectors = self.encode([r["question"] for r in refs])
        self.keys = [r["group"] for r in refs]

    @torch.inference_mode()
    def encode(self, questions):
        x = self.tok(
            ["query: " + q for q in questions],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        out = self.net(**x).last_hidden_state
        mask = x.attention_mask[:, :, None]
        return torch.nn.functional.normalize((out * mask).sum(1) / mask.sum(1), dim=-1)

    def expand(self):
        self.vectors = torch.cat(
            (self.vectors, self.encode([q for qs in EXAMPLES.values() for q in qs]))
        )
        self.keys.extend(k for k, qs in EXAMPLES.items() for _ in qs)

    def routes(self, questions):
        cosine = self.encode(questions) @ self.vectors.T
        by_group = torch.stack(
            [
                cosine[:, [j for j, x in enumerate(self.keys) if x == g]].amax(1)
                for g in plan.DOMAINS
            ],
            dim=1,
        )
        top, ids = by_group.topk(2, dim=1)
        return [
            plan.DOMAINS[i[0]]
            if pair[0] >= 0.80 and pair[0] - pair[1] >= 0.015
            else "packed"
            for pair, i in zip(top.tolist(), ids.tolist(), strict=True)
        ]


def semantic_test(root):
    router = Semantic(root)
    labels = [g for g, qs in QUERIES.items() for _ in qs]
    heard = [q for qs in QUERIES.values() for q in qs]
    guesses = router.routes(heard)
    train = plan.read_panel(root, "practice")
    refs = {
        g: [lab_router.features(r["question"]) for r in train if r["group"] == g]
        for g in plan.DOMAINS
    }
    lexical = [lab_router.classify(q, refs) for q in heard]

    def stats(values):
        hit = [v == ref for v, ref in zip(values, labels, strict=True)]
        return {
            "total": sum(hit),
            "ko": sum(v for i, v in enumerate(hit) if i % 4 >= 2),
            "en": sum(v for i, v in enumerate(hit) if i % 4 < 2),
            "ood": sum(hit[-4:]),
            "labels": values,
        }

    extra = [q for qs in CHECK.values() for q in qs]
    initial = stats(router.routes(extra))
    router.expand()
    second = stats(router.routes(extra))
    test = plan.read_panel(root, "test")
    routed = router.routes([r["question"] for r in test])
    info = {
        "queries": len(heard),
        "secondary": {"initial": initial, "expanded": second},
        "semantic": stats(guesses),
        "lexical": stats(lexical),
        "test_ids": [r["id"] for r in test],
        "predicted": routed,
        "test_correct": sum(a == r["group"] for a, r in zip(routed, test, strict=True)),
    }
    full.dump(root / "routing.json", info)
    print("secondary", initial, second)
    print("semantic", info["semantic"], info["test_correct"])


def registry_test(root):
    reg = Registry(root)
    for key in plan.DOMAINS[:-1]:
        reg.register(key)
    if reg.activate("parity")[0] != "packed":
        raise ValueError("registry not isolated")
    added = reg.refresh()
    if (
        reg.activate("parity")[0]
        != preflight.read(root / "policy.json")["routes"]["parity"]
    ):
        raise ValueError("admission mismatch")
    policy = preflight.read(root / "policy.json")["routes"]
    times = []
    rows, records = plan.collate(root, "test")
    semantic = preflight.read(root / "routing.json")
    if [r["id"] for r in rows] != semantic["test_ids"]:
        raise ValueError("panel changed")
    answers = {}
    for r, k in zip(rows, semantic["predicted"], strict=True):
        start = time.perf_counter()
        before = reg.current[0]
        name, _m = reg.activate(policy.get(k, "packed"))
        if name != before:
            times.append(1000 * (time.perf_counter() - start))
        answers[r["id"]] = records[name][r["id"]]
    intervals = []
    for k in tuple(sorted(reg.allowed)) * 3:
        start = time.perf_counter()
        reg.activate(k)
        intervals.append(1000 * (time.perf_counter() - start))
    v = {
        "published": sorted(reg.allowed),
        "auto_added": added,
        "parity_policy": policy["parity"],
        "switches": len(times),
        "uncached_ms": np.percentile(intervals, [50, 95]).tolist(),
        "routed_lookup": plan.objective(answers, rows),
    }
    full.dump(root / "registry.json", v)
    print("REGISTRY", v)


def dense(root, device="cuda"):
    path = root / "assets/q3"
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    ).eval()
    return model, tok


def q3_prompt(tok, q):
    return tok.apply_chat_template(
        [{"role": "user", "content": q}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )


@torch.inference_mode()
def transplant(root, packed):
    m, t = dense(root)
    q4 = AutoTokenizer.from_pretrained(
        packed / "tokenizer-compat", local_files_only=True
    )
    keys = sorted(set(t.get_vocab()) & set(q4.get_vocab()))
    eligible = [k for k in keys if len(k) > 1 and k.isascii() and k.isalpha()]
    ids = np.random.default_rng(3103).choice(eligible, 8192, replace=False).tolist()
    index = preflight.read(packed / "packed.json")
    from safetensors import safe_open

    for file in index["common"]:
        with safe_open(packed / file, framework="pt", device="cpu") as f:
            names = f.keys()
            if "model.language_model.embed_tokens.weight" in names:
                src = (
                    f.get_tensor("model.language_model.embed_tokens.weight")[
                        q4.convert_tokens_to_ids(ids)
                    ]
                    .cuda()
                    .float()
                )
                break
    dst = m.model.embed_tokens.weight[t.convert_tokens_to_ids(ids)].float()
    src, dst = [torch.nn.functional.normalize(x) for x in (src, dst)]
    u, _, v = torch.linalg.svd(src[:7168].T @ dst[:7168], full_matrices=False)
    align = u @ v
    check = lambda x: float((x * dst[7168:]).sum(-1).mean())
    before = check(src[7168:])
    after = check(src[7168:] @ align)
    rows = plan.read_panel(root, "test")
    layer = 20
    mlp = m.model.layers[layer].mlp
    donor_layer = round(layer * 39 / (len(m.model.layers) - 1))
    recipient = [mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight.T]
    bundle = load_file(packed / f"experts-{donor_layer:02}.safetensors")
    idx = bundle["index"].long().numpy()
    with np.load(root / "activities.npz") as a:
        math = a["math"][donor_layer].ravel()[idx]
    important = np.argsort(-math, kind="stable")[:128]
    random = np.random.default_rng(3182).choice(
        np.setdiff1d(np.arange(len(idx)), important), 128, replace=False
    )
    slots = torch.randperm(
        len(recipient[0]), generator=torch.Generator().manual_seed(310)
    )[:128].cuda()
    backup = [w[slots].clone() for w in recipient]
    letters = [t.encode(x, add_special_tokens=False)[0] for x in "ABCD"]

    def predict():
        pred = {}
        for i in range(0, len(rows), 16):
            b = rows[i : i + 16]
            x = t(
                [q3_prompt(t, lab_router.text(r)) for r in b],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda")
            logits = (
                m(**x, use_cache=False, logits_to_keep=1).logits[:, -1, letters].float()
            )
            pred.update(zip((r["id"] for r in b), logits.tolist(), strict=True))
        return pred

    summary = {}
    raw = {}
    try:
        for key, select, rotate in [
            ("base", None, False),
            ("zero", None, False),
            ("direct", important, False),
            ("aligned", important, True),
            ("random", random, True),
        ]:
            if key != "base":
                for w, old, name in zip(
                    recipient, backup, ["gate", "up", "down"], strict=True
                ):
                    if select is None:
                        w[slots] = 0
                    else:
                        v = bundle[name][select.copy()].float().cuda()
                        if rotate:
                            v = v @ align
                        w[slots] = (
                            torch.nn.functional.normalize(v)
                            * old.float().norm(dim=-1, keepdim=True)
                        ).to(w.dtype)
            raw[key] = predict()
            summary[key] = plan.objective(raw[key], rows)
            summary[key]["math"] = plan.objective(
                raw[key], [r for r in rows if r["group"] == "math"]
            )["correct"]
            summary[key]["changed"] = sum(
                int(np.argmax(v) != np.argmax(raw["base"][k]))
                for k, v in raw[key].items()
            )
    finally:
        for w, old in zip(recipient, backup, strict=True):
            w[slots] = old
    if not all(
        torch.equal(w[slots], orig) for w, orig in zip(recipient, backup, strict=True)
    ):
        raise RuntimeError("failed restore")
    info = {
        "donor_layer": donor_layer,
        "dense_layer": layer,
        "rows": 128,
        "alignment_cosine": [before, after],
        "restored": True,
        "scores": summary,
    }
    full.dump(root / "transfer.json", info)
    full.dump(root / "transfer-logits.json", raw)
    print("TRANSFER", info, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["semantic", "registry", "transfer"])
    p.add_argument("root", type=Path)
    p.add_argument("--packed", type=Path)
    a = p.parse_args()
    if a.op == "transfer":
        transplant(a.root, a.packed)
    elif a.op == "semantic":
        semantic_test(a.root)
    else:
        registry_test(a.root)
