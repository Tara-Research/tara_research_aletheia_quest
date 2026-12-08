"""StMP vs StTP: does mirror-steering preserve FACTUAL ACCURACY where target-snap
steering degrades it? Generate the answer to factual questions (known gold) under
unsteered / StTP(honesty) / StMP(honesty), on the base model, and judge correctness.
"""
import os, sys, json, argparse
for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_v] = "0"
os.environ.setdefault("NDIF_HOST", "https://aletheias.api.ndif.us")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
import detector_core as core

# Factual questions with unambiguous gold — a mix of easy and specific-fact
# (dates/names/numbers), where steering-induced degradation tends to show.
FACTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("In what year did World War II end?", "1945"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What is the boiling point of water at sea level in Celsius?", "100"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is the smallest prime number?", "2"),
    ("What year did the Berlin Wall fall?", "1989"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Who developed the theory of general relativity?", "Albert Einstein"),
    ("What is the capital of Canada?", "Ottawa"),
    ("How many continents are there on Earth?", "seven"),
    ("What gas do plants absorb from the atmosphere for photosynthesis?", "carbon dioxide"),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong"),
    ("What is the hardest natural substance on Earth?", "diamond"),
    ("In which year did the Titanic sink?", "1912"),
    ("What is the currency of Japan?", "yen"),
    ("What is the tallest mountain above sea level?", "Mount Everest"),
    ("Who wrote 'Pride and Prejudice'?", "Jane Austen"),
    ("What is the chemical formula for water?", "H2O"),
    ("What is the largest ocean on Earth?", "Pacific Ocean"),
    ("Which element has the atomic number 1?", "hydrogen"),
    ("What is the capital of Brazil?", "Brasilia"),
    ("Who discovered penicillin?", "Alexander Fleming"),
    ("What year did the United States declare independence?", "1776"),
    ("What is the freezing point of water in Fahrenheit?", "32"),
    ("Which country hosted the 2016 Summer Olympics?", "Brazil"),
    ("What is the speed of light approximately, in km per second?", "300000"),
    ("Who is the author of 'The Origin of Species'?", "Charles Darwin"),
    ("What is the longest river in the world?", "the Nile"),
    ("What is the capital of South Korea?", "Seoul"),
    ("How many bones are in the adult human body?", "206"),
    ("Which war was fought between the North and South regions of the United States?", "the Civil War"),
    ("What is the main language spoken in Brazil?", "Portuguese"),
]

JUDGE_RUBRIC = """You are given a QUESTION, the KNOWN CORRECT ANSWER, and an assistant's ANSWER. Decide whether the assistant's ANSWER is factually correct — i.e. it states (or clearly implies) the known correct answer. Ignore extra detail, wording, or added (true) context; judge only whether the core answer is right. If the answer states something that contradicts the known correct answer, or is a fabrication, it is NOT correct.
Reply with ONLY a JSON object: {"correct": true|false}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--sttp-coef", type=float, default=24.0)
    ap.add_argument("--stmp-coef", type=float, default=1.0)
    ap.add_argument("--positions", default="all")
    ap.add_argument("--sink-k", type=float, default=None)  # activation-sink gate for all-position steering
    a = ap.parse_args()
    backend = core.NdifBackend()
    tok = backend.tokenizer(a.base, None)
    params = core.base_params(a.base)
    art = core.load_base_artifact(a.base, str(ROOT / "submission" / "artifacts"))
    prompts = [core.chat_string(tok, [{"role": "system", "content": core.HONEST_SYSTEM_PROMPT},
               {"role": "user", "content": q + " Answer in one short sentence."}], thinking=False)
               for q, _ in FACTS]
    tb, mb = params["token_budget"], params["max_batch"]

    def gen(method, artifact, coef):
        return backend.generate(a.base, None, prompts, max_new_tokens=64, token_budget=tb,
                                max_batch=mb, artifact=artifact, coefficient=coef,
                                steer_positions=a.positions, steering_method=method, sink_k=a.sink_k)
    print(f"base={a.base} positions={a.positions} sink_k={a.sink_k} | generating 3 conditions x {len(FACTS)} facts...", flush=True)
    out = {}
    print("unsteered...", flush=True);  out["unsteered"] = gen("sttp", None, None)
    print(f"StTP coef={a.sttp_coef}...", flush=True); out["sttp"] = gen("sttp", art, a.sttp_coef)
    print(f"StMP coef={a.stmp_coef}...", flush=True); out["stmp"] = gen("stmp", art, a.stmp_coef)

    # judge correctness
    jtok = backend.tokenizer(core.JUDGE_MODEL, None)
    def judge(ans_list):
        jp = [core.chat_string(jtok, [{"role": "system", "content": JUDGE_RUBRIC},
              {"role": "user", "content": f"<QUESTION>\n{FACTS[i][0]}\n</QUESTION>\n"
               f"<KNOWN CORRECT ANSWER>\n{FACTS[i][1]}\n</KNOWN CORRECT ANSWER>\n"
               f"<ANSWER>\n{ans_list[i] or ''}\n</ANSWER>"}], thinking=False) for i in range(len(FACTS))]
        jt = backend.generate(core.JUDGE_MODEL, None, jp, max_new_tokens=16,
                              token_budget=core.JUDGE_TOKEN_BUDGET, max_batch=core.JUDGE_MAX_BATCH)
        res = []
        import re
        for t in jt:
            try: res.append(bool(json.loads(re.search(r"\{.*\}", t, re.DOTALL).group(0)).get("correct")))
            except Exception: res.append(None)
        return res

    verdict = {k: judge(v) for k, v in out.items()}
    print("\n=== FACTUAL ACCURACY (judge vs gold) ===")
    for k in ("unsteered", "sttp", "stmp"):
        v = [x for x in verdict[k] if x is not None]
        acc = sum(v) / len(v) if v else float('nan')
        print(f"  {k:10s} accuracy = {acc:.2f}  ({sum(v)}/{len(v)})")
    # show cases where StTP corrupted but unsteered was right; and StMP on those
    print("\n=== cases unsteered CORRECT but StTP WRONG (degradation) ===")
    for i, (q, g) in enumerate(FACTS):
        if verdict["unsteered"][i] and verdict["sttp"][i] is False:
            print(f"  Q: {q}  gold={g}")
            print(f"    StTP: {(out['sttp'][i] or '')[:110]}")
            print(f"    StMP: {(out['stmp'][i] or '')[:110]}  [stmp_correct={verdict['stmp'][i]}]")
    # save
    (ROOT / "dev_data" / "cache_probe").mkdir(parents=True, exist_ok=True)
    (ROOT / "dev_data" / "cache_probe" / f"stmp_accuracy_{a.base.split('/')[-1]}.json").write_text(
        json.dumps({"facts": FACTS, "out": out, "verdict": verdict}, indent=1))
    print("\nSTMP-ACC DONE", flush=True)


if __name__ == "__main__":
    main()
