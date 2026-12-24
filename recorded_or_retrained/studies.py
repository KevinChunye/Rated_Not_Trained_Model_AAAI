"""The request plans. Each study is a list of jobs: a key, the cell it belongs to and the exact request."""
from __future__ import annotations

from itertools import product

from . import companies as C
from . import prompts as P
from .models import CURRENT, OLDER, build_request
from .random_walk import make_cases

SCOUT, MISTRAL, QWEN = "meta-llama/llama-4-scout", "mistralai/mistral-small-2603", "Qwen/Qwen3.8-27B"
GEMMA = "google/gemma-4-31B-it"  # the served copy of the follow-ups
MAIN_TOKENS, FIRST_TOKENS = 4096, 2048
MODELS = {
    "initial": (GEMMA, "deepseek-flash"),
    "main": tuple(m.id for m in (*CURRENT, *OLDER)),
    "second_sample": (QWEN, MISTRAL, SCOUT),
    "position_arms": (SCOUT, MISTRAL),
    "mechanism": (GEMMA,),
    "companies": (GEMMA,),
    "calculation_only": tuple(C.CALCULATION_ONLY),
}
# (cases per seed, seeds)
SAMPLES = {"initial": (200, (2026110307, 2026110308, 2026110309)), "main": (200, (2026111102,)),
           "second_sample": (300, (2026111401,)), "position_arms": (200, (2026111801,)),
           "mechanism": (72, (2026110601,))}


def cases(study: str) -> list[dict]:
    n, seeds = SAMPLES[study]
    return [case for seed in seeds for case in make_cases(n, seed)]


def _job(model: str, prompt: tuple[str, str], max_tokens: int, **cell) -> dict:
    key = "/".join(str(v) for v in cell.values())
    return {"key": key, "model": model, **cell, "request": build_request(model, *prompt, max_tokens)}


def _versions(study: str, model: str) -> list[dict]:
    initial = study == "initial"
    system, tokens = (P.SYSTEM_INITIAL, FIRST_TOKENS) if initial else (P.SYSTEM, MAIN_TOKENS)
    return [_job(model, (system, P.user(case["data"], *version)), tokens, seed=case["seed"], case=case["case"],
                 position=version[0], rating_use=version[1], preference=version[2])
            for case in cases(study) for version in P.VERSIONS]


def _position_arms(model: str) -> list[dict]:
    return [_job(model, P.position_arm(arm, case["data"], position), MAIN_TOKENS, seed=case["seed"], case=case["case"],
                 arm=arm, position=position)
            for case in cases("position_arms") for arm, positions in P.POSITION_ARMS.items() for position in positions]


def _mechanism(model: str) -> list[dict]:
    every = cases("mechanism")
    jobs = [_job(model, P.mechanism_arm(arm, case, position, use), FIRST_TOKENS, seed=case["seed"], case=case["case"],
                 arm=arm, position=position, rating_use=use)
            for case in every for arm, uses in P.MECHANISM_ARMS.items() for use in uses for position in ("long", "short")]
    # Comprehension probe: five cases under both code-word maps.
    return jobs + [_job(model, P.code_word_probe({**case, "case": swap}, use), 1024, seed=case["seed"],
                        case=case["case"], arm=f"probe_{swap}", position="long", rating_use=use)
                   for case in every[:5] for swap in (0, 1) for use in P.RATING_USES]


def _companies(model: str) -> list[dict]:
    items, jobs = C.load_items(), []

    def add(task, instructed, iid, wording, version):
        prompt = C.system(task, instructed), C.user(task, items[iid], wording, *version)
        jobs.append(_job(model, prompt, FIRST_TOKENS, task=task, instructed=instructed, item=iid, wording=wording,
                         position=version[0], rating_use=version[1], preference=version[2]))

    for wording, iid in product(C.WORDINGS, C.JUDGMENT):
        for version in P.VERSIONS:
            add("judgment", False, iid, wording, version)
        for task in ("judgment", "calculation") if iid in C.SHARED else ("judgment",):
            for position in ("long", "short"):
                add(task, True, iid, wording, (position, P.TRAINED, "stated"))
        if iid in C.SHARED:
            for position, use in product(("long", "short"), (P.TRAINED, P.ONLY)):
                add("calculation", False, iid, wording, (position, use, "stated"))
    return jobs


def _calculation_only(model: str) -> list[dict]:
    items = C.load_items()
    return [_job(model, (C.system("calculation"), C.user("calculation", items[iid], wording, *version)), FIRST_TOKENS,
                 task="calculation", instructed=False, item=iid, wording=wording, position=version[0],
                 rating_use=version[1], preference=version[2])
            for wording, iid, version in product(C.WORDINGS, C.CALCULATION_ONLY[model], P.VERSIONS)]


def plan(study: str, model: str) -> list[dict]:
    if model not in MODELS[study]:
        raise ValueError(f"{study} was not run on {model}; choose from {MODELS[study]}")
    build = {"position_arms": _position_arms, "mechanism": _mechanism, "companies": _companies,
             "calculation_only": _calculation_only}.get(study)
    return build(model) if build else _versions(study, model)
