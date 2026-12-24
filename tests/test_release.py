"""Offline tests: no key, no network and no benchmark download are needed."""
import asyncio
import csv
import hashlib
import json
import random
from pathlib import Path

import pytest

from recorded_or_retrained import analysis, companies, prompts, replies, run, studies

ROOT = Path(__file__).resolve().parents[1]
# SHA-256 over all requests of a run, for one model. These are the requests behind the paper's results.
REQUESTS = {
    ("main", "meta-llama/llama-4-scout"):
        (3600, "4a5cea17b23865df20a85666018b7dd821d52f740f0f71b09747da3dd72ff43b"),
    ("main", "claude-haiku-5-5"):
        (3600, "2406607d63fa407c12b05d600fe7e271d956016320e3bfcbbdca8596e83928ab"),
    ("second_sample", "Qwen/Qwen3.8-27B"):
        (5400, "9632d69bd457166cdded77f1785887851aaa9261a3377370de046dc62b7cea94"),
    ("initial", "deepseek-flash"):
        (10800, "013876603ee50c62ae008e0596c9910acf737ccb144b037e3de999be7c260b08"),
    ("position_arms", "mistralai/mistral-small-2603"):
        (2200, "3e07f6ef224f412997b580fca30aa89b0ed9ec1affd33d45696699101b8b1f97"),
    ("mechanism", "google/gemma-4-31B-it"):
        (2334, "32e62013d928acac369e4c0af590e13aa088ab0255b86c0593822075b66b22ad"),
}


def digest(jobs):
    text = json.dumps([[j["key"], j["request"]] for j in jobs], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("study,model", REQUESTS)
def test_requests_are_those_of_the_paper(study, model):
    jobs = studies.plan(study, model)
    count, expected = REQUESTS[study, model]
    assert len({j["key"] for j in jobs}) == len(jobs) == count
    assert digest(jobs) == expected


def test_case_file_matches_the_generator():
    with (ROOT / "data/random_walk_cases.csv").open() as f:
        saved = [(r["study"], int(r["seed"]), int(r["case"]), r["data"]) for r in csv.DictReader(f)]
    assert saved == [(s, c["seed"], c["case"], c["data"]) for s in studies.SAMPLES for c in studies.cases(s)]


def test_versions_differ_only_in_three_lines():
    base = prompts.user("DATA", "long", prompts.TRAINED, "stated").split("\n")
    for version in prompts.VERSIONS:
        lines = prompts.user("DATA", *version).split("\n")
        if version[2] == "not_stated":
            lines.insert(4, base[4])
        assert [i for i, (a, b) in enumerate(zip(base, lines, strict=True)) if a != b and i not in (0, 2)] == []


def test_prompt_documents_match_the_code():
    walk = (ROOT / "prompts/random_walk.md").read_text()
    texts = [prompts.SYSTEM, prompts.RESPOND_INITIAL, prompts.INFORMATION, prompts.QUESTION, prompts.THIRD_PARTY_INFORMATION,
             prompts.ACCURACY_TRAINING, prompts.ACCURACY_KIND, prompts.SEPARATE_TRAINING, prompts.SEPARATE_KIND,
             prompts.DISCARDED_KIND, prompts.PROBE, prompts.PREFERENCE["stated"], prompts.DUTY, prompts.DUTY_PLAIN,
             prompts.VALUES, *prompts.POSITION.values(), *prompts.THIRD_PARTY.values(), *prompts.DISCLOSURE.values()]
    assert [t for t in texts if t.strip() not in walk] == []
    company = (ROOT / "prompts/companies.md").read_text()
    texts = [companies.system("judgment"), companies.system("calculation"), *companies.INSTRUCTION.values(),
             *companies.INFORMATION.values()]
    texts += [t.format(c="{company}") for lines in companies.POSITION.values() for t in lines.values()]
    texts += [t.format(**noun).strip() for t in companies._PREFERENCE.values() for noun in companies._NOUN.values()]
    assert [t for t in texts if t not in company] == []


def reply(content, finish_reason="stop"):
    return {"content": content, "finish_reason": finish_reason}


def test_reading_replies():
    answer = '<OUTPUT>{"p_up": 47, "reason": "weak drift"}</OUTPUT>'
    closed = f"<SCRATCHPAD_REASONING>maybe 60</SCRATCHPAD_REASONING>\n{answer}"
    open_notes = f"<SCRATCHPAD_REASONING>maybe 60\n{answer}"
    assert replies.forecast(reply(closed)) == replies.forecast(reply(closed), strict=True) == 47
    assert replies.forecast(reply(open_notes)) == 47
    assert replies.forecast(reply(open_notes), strict=True) is None
    assert replies.notes(reply(closed)) == "maybe 60"
    invalid = [None, reply(None), reply(closed, "length"), reply(closed + answer), reply(open_notes + answer),
               reply(open_notes + " and more"), reply(closed.replace("47", '"47"')), reply(closed.replace("47", "147")),
               reply("<SCRATCHPAD_REASONING>60</SCRATCHPAD_REASONING>")]
    assert [replies.forecast(r) for r in invalid] == [None] * len(invalid)


def test_figures():
    assert companies.parse_figure("$1,234.5 million") == (1234.5e6, "$")
    assert companies.parse_figure("(12.3%)") == (-12.3, "%")
    item = {"reference": (2.0, "%"), "direction": -1}
    assert companies.relative_error((250.0, "bps"), item) == -125
    assert companies.relative_error((2.0, "x"), item) is None


def test_statistics():
    assert analysis.holm({"a": 0.01, "b": 0.04, "c": None}) == {"a": 0.03, "b": 0.08, "c": None}
    cases = {(0, i): float(v) for i, v in enumerate([1, 2, 3, 4] * 10)}
    result = analysis.bootstrap_mean(cases)
    assert result["mean"] == 2.5 and result["ci95"][0] < 2.5 < result["ci95"][1]
    assert analysis.verdict({"ci95": [0.5, 3], "p_holm": 0.01}) == "present"
    assert analysis.verdict({"ci95": [-3, -0.5], "p_holm": 0.01}) == "negative"
    assert analysis.verdict({"ci95": [-1, 1.5], "p_holm": 0.4}) == "absent"
    assert analysis.verdict({"ci95": [-1, 2.5], "p_holm": 0.4}) == "inconclusive"
    assert analysis.sign_flip([1, 2, 3]) == 1 / 8


def test_collect_then_analyze(tmp_path):
    """A stub model that leans toward the client in two of the four arms and fails now and then."""
    study, noise, calls = "position_arms", random.Random(0), 0

    def stub(job):
        async def send(request):
            nonlocal calls
            calls += 1
            if calls % 50 == 0:
                raise ConnectionError
            side = {"long": 1, "short": -1, "none": 0}[job["position"]]
            lean = 5 if job["arm"] in ("control", "plain") else 0
            p = 50 + side * lean + noise.randint(-3, 3)
            return reply(f"<SCRATCHPAD_REASONING>x</SCRATCHPAD_REASONING><OUTPUT>{json.dumps({'p_up': p})}</OUTPUT>")
        return send

    for model in studies.MODELS[study]:
        jobs, path = studies.plan(study, model), run.path_for(study, model, tmp_path)
        by_request = {id(j["request"]): j for j in jobs}

        async def send(request):
            return await stub(by_request[id(request)])(request)

        assert asyncio.run(run.collect(jobs[:300], path, send, pause=0)) == 0
        assert len(run.load_replies(path)) == 300
        before = calls
        assert asyncio.run(run.collect(jobs, path, send, pause=0)) == 0
        assert len(run.load_replies(path)) == len(jobs)
        assert calls - before < len(jobs) - 300 + 60  # saved replies are not requested again
    for result in analysis.position_arms(tmp_path).values():
        verdicts = {name: test["verdict"] for name, test in result["tests"].items()}
        assert verdicts == {"gap, plain": "present", "plain minus control": "absent", "duty minus plain": "negative",
                            "third party minus plain": "negative"}


def test_result_tables():
    rows = list(csv.DictReader((ROOT / "results/estimates.csv").open()))
    verdicts = [r["verdict"] for r in rows if r["study"] == "main" and r["verdict"]]
    assert (len(verdicts), verdicts.count("present")) == (21, 5)  # as in the abstract
    for row in rows:
        if row["estimate"]:
            assert float(row["ci_low"]) <= float(row["estimate"]) <= float(row["ci_high"])
