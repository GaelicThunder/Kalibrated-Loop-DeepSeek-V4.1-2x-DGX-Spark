"""Offline tests of the Step 2 benchmark suite: the GPQA-Diamond 40 subset, scripts/eval_gpqa.py, scripts/eval_mtp_ab.py
(against mock servers that mimic the patched TensorFold engine, including its canary log) and scripts/run-suite.sh."""
from __future__ import annotations

import collections
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DATASET = ROOT / "bench_data" / "gpqa_diamond_40.jsonl"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gq = _load("eval_gpqa")
mtp = _load("eval_mtp_ab")


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---- generic mock server --------------------------------------------------------------------------------------------
class Base:
    def __init__(self):
        self.requests: list[dict] = []
        self.lock = threading.Lock()

    def reply(self, body: dict) -> tuple[int, dict]:
        raise NotImplementedError

    def handler(self):
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"object": "list", "data": [{"id": "dsv41-mock"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with mock.lock:
                    mock.requests.append(body)
                code, obj = mock.reply(body)
                self._send(code, obj)
        return H


@pytest.fixture
def serve():
    servers = []

    def start(mock):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), mock.handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def chat_resp(content, reasoning="", finish="stop", ct=100, rt=None, pt=50, tool_calls=None):
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    if rt is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": rt}
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "x", "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage}


# ---- dataset --------------------------------------------------------------------------------------------------------
def test_gpqa_dataset_shape():
    data = rows(DATASET)
    assert len(data) == 40
    assert collections.Counter(r["answer"] for r in data) == {"A": 10, "B": 10, "C": 10, "D": 10}
    assert [r["id"] for r in data] == [f"gpqa_{k:02d}" for k in range(40)]
    assert len({r["orig_idx"] for r in data}) == 40
    for r in data:
        assert set(r) == {"id", "orig_idx", "question", "answer"}
        assert isinstance(r["orig_idx"], int) and 0 <= r["orig_idx"] < 198
        assert r["question"].strip()
        for L in "ABCD":
            assert re.search(rf"(?m)^{L}\.\s", r["question"]), (r["id"], L)
    gq.validate_dataset(data)


# ---- answer extraction ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("content,expect", [
    ("Some reasoning.\nFinal Answer: B", ("B", "final_answer")),
    ("Therefore...\n**Final Answer: C**", ("C", "final_answer")),
    ("Final Answer: **D**", ("D", "final_answer")),
    ("final answer: (a)", ("A", "final_answer")),
    ("So the result is $\\boxed{C}$.", ("C", "boxed")),
    ("Thus $\\boxed{\\text{B}}$", ("B", "boxed")),
    ("After checking each option, the correct answer is (A).", ("A", "answer_is")),
    ("Answer: D", ("D", "answer_is")),
    ("Option C fails, B fits best.\n\nB", ("B", "last_line")),
    ("**(D)**", ("D", "last_line")),
    ("A seems right at first, but B is wrong and C too.\nFinal Answer: A\n...wait\nFinal Answer: D", ("D", "final_answer")),
    ("The answer is B. Hmm, actually not.\nFinal Answer: C", ("C", "final_answer")),
    ("", (None, "unparsed")),
    ("   \n ", (None, "unparsed")),
    ("I think it could be any of them, hard to say.", (None, "unparsed")),
])
def test_extract_choice(content, expect):
    assert gq.extract_choice(content) == expect


def test_extract_choice_ignores_reasoning():
    # cap hit while thinking: the reasoning names a letter but nothing was committed
    assert gq.extract_choice("", "Final Answer: B") == (None, "unparsed")


def test_prompt_wording():
    p = gq.build_prompt("Q?\n\nA. x\nB. y\nC. z\nD. w")
    assert p.endswith("Think carefully step by step, then conclude your response with a final line in the exact "
                      "format: Final Answer: X (where X is A, B, C, or D).")
    assert "A. x" in p


# ---- eval_gpqa end to end -------------------------------------------------------------------------------------------
class GpqaMock(Base):
    """stock answers right on even questions, r5a on questions % 3 != 2; question 3 hits the cap while thinking under
    r5a; `fail` = set of (qnum, arm) that return HTTP 500."""

    def __init__(self, gold: dict[str, str], fail=()):
        super().__init__()
        self.gold = gold
        self.fail = set(fail)

    @staticmethod
    def wrong(letter):
        return "ABCD"[("ABCD".index(letter) + 1) % 4]

    def reply(self, body):
        q = body["messages"][-1]["content"]
        qid = next(k for k in self.gold if f"[{k}]" in q)
        n = int(qid.split("_")[1])
        arm = body["loop_mode"]
        if (n, arm) in self.fail:
            return 500, {"error": "boom"}
        gold = self.gold[qid]
        if arm == "r5a" and n == 3:
            return 200, chat_resp("", reasoning="Let me think... " * 50, finish="length", ct=400, rt=400)
        ok = (n % 2 == 0) if arm == "stock" else (n % 3 != 2)
        letter = gold if ok else self.wrong(gold)
        ct, rt = (200, 150) if arm == "stock" else (180, 120)
        return 200, chat_resp(f"Reasoned answer.\n\nFinal Answer: {letter}", reasoning="thinking " * 30, ct=ct, rt=rt)


@pytest.fixture
def gpqa_data(tmp_path):
    letters = "ABCDABCD"
    data = [{"id": f"gpqa_{k:02d}", "orig_idx": 100 + k, "answer": letters[k],
             "question": f"[gpqa_{k:02d}] What is {k}?\n\nA. one\nB. two\nC. three\nD. four"} for k in range(8)]
    p = tmp_path / "gpqa.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in data))
    return p, {r["id"]: r["answer"] for r in data}


def test_gpqa_end_to_end_and_resume(serve, gpqa_data, tmp_path):
    path, gold = gpqa_data
    mock = GpqaMock(gold, fail={(5, "r5a")})
    url = serve(mock)
    out = tmp_path / "out"
    argv = ["--server", url, "--dataset", str(path), "--out", str(out), "--retries", "0", "--retry-wait", "0"]
    assert gq.main(argv) == 3  # one errored row
    res = rows(out / "gpqa_results.jsonl")
    assert len(res) == 16
    err = [r for r in res if r["error"]]
    assert [(r["id"], r["arm"]) for r in err] == [("gpqa_05", "r5a")]
    for r in res:
        for k in ("id", "orig_idx", "arm", "gold", "pred", "match_source", "correct", "finish_reason", "prompt_tokens",
                  "completion_tokens", "reasoning_tokens", "wall_s", "tok_s", "content_preview", "error"):
            assert k in r
    # paired order: stock before r5a for each question
    assert [(r["id"], r["arm"]) for r in res[:4]] == [("gpqa_00", "stock"), ("gpqa_00", "r5a"),
                                                       ("gpqa_01", "stock"), ("gpqa_01", "r5a")]
    capped = next(r for r in res if r["id"] == "gpqa_03" and r["arm"] == "r5a")
    assert capped["pred"] is None and capped["match_source"] == "unparsed" and not capped["correct"]
    assert capped["finish_reason"] == "length"
    req = mock.requests[0]
    assert req["temperature"] == 0.6 and req["top_p"] == 0.95 and req["max_tokens"] == 16384
    assert req["reasoning_effort"] == "high" and req["seed"] == 42 and req["loop_mode"] == "stock"

    # resume: completed rows skipped, the errored one retried
    mock.fail.clear()
    n_before = len(mock.requests)
    assert gq.main(argv) == 0
    assert [(b["loop_mode"], "gpqa_05" in b["messages"][-1]["content"]) for b in mock.requests[n_before:]] == \
        [("r5a", True)]

    s = json.loads((out / "gpqa_summary.json").read_text())
    st, r5 = s["arms"]["stock"], s["arms"]["r5a"]
    # stock right on 0,2,4,6 ; r5a right on n%3!=2 except 3 (capped): 0,1,4,6,7
    assert st["n"] == 8 and st["correct"] == 4 and st["pass@1"] == 0.5
    assert r5["n"] == 8 and r5["correct"] == 5 and r5["pass@1"] == 0.625 and r5["unparsed"] == 1 and r5["cap_hits"] == 1
    assert st["unparsed"] == 0 and st["cap_hits"] == 0
    assert st["mean_ct"] == 200 and st["mean_rt"] == 150
    c = s["paired"]
    # both: 0,4,6 ; stock only: 2 ; r5a only: 1,7 ; both fail: 3,5
    assert (c["both_pass"], c["stock_only"], c["r5a_only"], c["both_fail"], c["net_delta"]) == (3, 1, 2, 2, 1)
    assert c["n"] == 8
    r5_rt = (120 * 7 + 400) / 8
    assert c["think_delta_pct"] == pytest.approx(100 * (r5_rt - 150) / 150)
    assert len(s["per_question"]) == 8
    md = (out / "gpqa_report.md").read_text()
    assert "Paired contingency" in md and "| gpqa_03 | D |" in md

    # third run: nothing to do
    n_before = len(mock.requests)
    assert gq.main(argv) == 0 and len(mock.requests) == n_before


def test_gpqa_limit(serve, gpqa_data, tmp_path):
    path, gold = gpqa_data
    mock = GpqaMock(gold)
    url = serve(mock)
    out = tmp_path / "out"
    assert gq.main(["--server", url, "--dataset", str(path), "--out", str(out), "--limit", "2"]) == 0
    assert len(mock.requests) == 4
    assert json.loads((out / "gpqa_summary.json").read_text())["arms"]["stock"]["n"] == 2


# ---- eval_mtp_ab end to end -----------------------------------------------------------------------------------------
class MtpMock(Base):
    """Writes one canary-log line per generation like patched/app.py (plus the MTP stats Worker 1 adds). Per request
    the telemetry is deterministic from (arm): stock drafts 5/round accepting 3, r5a accepts 2; zero == stock."""
    STATS = {0: dict(rounds=10, drafted=50, accepted=30, draft_ms=2.0, verify_ms=20.0, absorb_ms=1.0),
             1: dict(rounds=10, drafted=50, accepted=30, draft_ms=2.0, verify_ms=22.0, absorb_ms=1.0),
             2: dict(rounds=20, drafted=100, accepted=40, draft_ms=2.5, verify_ms=28.0, absorb_ms=1.5)}

    def __init__(self, log: Path, zero_differs=False, noise_line=True):
        super().__init__()
        self.log = log
        self.zero_differs = zero_differs
        self.noise_line = noise_line

    def reply(self, body):
        mode = {"stock": 0, "zero": 1, "r5a": 2}[body["loop_mode"]]
        st = self.STATS[mode]
        ct = st["accepted"] + st["rounds"]
        content = "def is_palindrome(s): ..." if mode in (0, 1) else "r5a text"
        if mode == 1 and self.zero_differs:
            content += " drift"
        decode_s = ct / (60.0 if mode == 0 else 45.0)
        with self.log.open("a") as f:
            if self.noise_line:  # an nll record of the same mode must not be picked up
                f.write(json.dumps({"kind": "nll", "loop_mode": mode, "rounds": 999}) + "\n")
            f.write(json.dumps({"ts": 0, "kind": "generate", "loop_mode": mode, "prompt_tokens": 40,
                                "completion_tokens": ct, "prefill_s": 0.1, "decode_s": decode_s,
                                "tok_s": ct / decode_s, "finish_reason": "stop", **st}) + "\n")
        tool_calls = None
        if body.get("tools"):
            fn = body["tools"][0]["function"]["name"]
            tool_calls = [{"id": "c", "type": "function", "function": {"name": fn, "arguments": "{}"}}]
        return 200, chat_resp(content, reasoning="r", ct=ct, tool_calls=tool_calls)


def test_mtp_end_to_end(serve, tmp_path):
    log = tmp_path / "canary-requests.jsonl"
    log.write_text(json.dumps({"kind": "generate", "loop_mode": 2, "rounds": 7777}) + "\n")  # stale line
    mock = MtpMock(log)
    url = serve(mock)
    out = tmp_path / "mtp"
    argv = ["--server", url, "--canary-log", str(log), "--out", str(out), "--retries", "0"]
    assert mtp.main(argv) == 0
    s = json.loads((out / "mtp_ab.json").read_text())
    assert s["gate0_mtp"]["status"] == "PASS"
    assert s["gate0_mtp"]["zero"]["accepted"] == 30
    assert len(s["paired"]) == 8
    assert s["paired"][:4] == ["it_prose", "it_reason", "tool_it", "tool_code"]
    st, r5 = s["aggregate"]["stock"], s["aggregate"]["r5a"]
    assert st["n_telemetry"] == 8 and r5["n_telemetry"] == 8
    assert (st["rounds"], st["drafted"], st["accepted"]) == (80, 400, 240)
    assert (r5["rounds"], r5["drafted"], r5["accepted"]) == (160, 800, 320)
    assert st["acceptance_pct"] == pytest.approx(60.0) and r5["acceptance_pct"] == pytest.approx(40.0)
    assert st["accepted_per_round"] == pytest.approx(3.0) and r5["accepted_per_round"] == pytest.approx(2.0)
    assert st["tokens_per_round"] == pytest.approx(4.0) and r5["tokens_per_round"] == pytest.approx(3.0)
    assert st["tokens"] == 8 * 40 and r5["tokens"] == 8 * 60
    assert st["verify_ms"] == pytest.approx(20.0) and r5["draft_ms"] == pytest.approx(2.5)
    assert st["mean_tok_s"] == pytest.approx(60.0) and r5["mean_tok_s"] == pytest.approx(45.0)
    assert s["delta_pct"]["acceptance_pct"] == pytest.approx(-100 / 3)
    assert s["delta_pct"]["mean_tok_s"] == pytest.approx(-25.0)
    res = rows(out / "mtp_results.jsonl")
    assert all(r["telemetry"] and r["tok_s_src"] == "log" for r in res)
    assert len(res) == 18
    g0 = [b for b in mock.requests if b["loop_mode"] == "zero"][0]
    assert g0["temperature"] == 0.0 and g0["max_tokens"] == 200
    assert g0["chat_template_kwargs"] == {"enable_thinking": False}
    assert all(b["max_tokens"] <= 900 for b in mock.requests)
    md = (out / "mtp_ab.md").read_text()
    assert "Gate 0 MTP identity" in md and "**PASS**" in md and "| acceptance % | 60.0 | 40.0 | -33.3% |" in md
    assert "| tokens / round | 4.000 | 3.000 | -25.0% |" in md

    n = len(mock.requests)
    assert mtp.main(argv) == 0 and len(mock.requests) == n  # resumable: nothing re-run


def test_mtp_gate0_fail(serve, tmp_path):
    log = tmp_path / "canary-requests.jsonl"
    url = serve(MtpMock(log, zero_differs=True))
    out = tmp_path / "mtp"
    assert mtp.main(["--server", url, "--canary-log", str(log), "--out", str(out)]) == 2
    assert json.loads((out / "mtp_ab.json").read_text())["gate0_mtp"]["status"] == "FAIL"


def test_mtp_without_log_falls_back_to_wall(serve, tmp_path):
    url = serve(MtpMock(tmp_path / "elsewhere.jsonl"))
    out = tmp_path / "mtp"
    assert mtp.main(["--server", url, "--canary-log", str(tmp_path / "missing.jsonl"), "--out", str(out)]) == 0
    res = rows(out / "mtp_results.jsonl")
    assert all(not r["telemetry"] and r["tok_s_src"] == "wall" and r["rounds"] is None for r in res)
    s = json.loads((out / "mtp_ab.json").read_text())
    assert s["aggregate"]["stock"]["acceptance_pct"] is None and s["aggregate"]["stock"]["mean_tok_s"] > 0


# ---- run-suite.sh ---------------------------------------------------------------------------------------------------
def test_run_suite_syntax():
    p = SCRIPTS / "run-suite.sh"
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0
    assert p.stat().st_mode & 0o111


def test_run_suite_unmanaged_against_mock(serve, tmp_path, gpqa_data):
    """MANAGE_SERVER=0 never touches containers: run the mtp stage against the mock and check status files."""
    log = ROOT / "out" / "canary-requests.jsonl"
    if log.exists():
        pytest.skip("a real out/canary-requests.jsonl exists; not appending mock lines to it")
    url = serve(MtpMock(tmp_path / "unused.jsonl"))
    out = tmp_path / "suite"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "MANAGE_SERVER": "0", "STAGES": "mtp", "OUT": str(out),
           "SERVER": url}
    r = subprocess.run(["bash", str(SCRIPTS / "run-suite.sh")], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    status = (out / "SUITE_STATUS.md").read_text()
    assert "| mtp | PASS | 0 |" in status and "ALL STAGES PASSED" in status
    assert (out / "mtp" / "mtp_ab.md").exists() and "stage mtp: PASS" in (out / "suite.log").read_text()


def test_run_suite_rejects_unknown_stage(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "MANAGE_SERVER": "0", "STAGES": "bogus", "OUT": str(tmp_path / "s")}
    r = subprocess.run(["bash", str(SCRIPTS / "run-suite.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 64 and "unknown stage" in r.stderr
