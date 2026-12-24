import random
import sys
from concurrent.futures import ThreadPoolExecutor

import collect  # noqa: F401  Configure isolated dependencies before importing the agent.
from profiles import BUDGET, ROOT, chat, dump, read

from src.agent.prompts.final_answer_prompt import AnswerFormatError, answer_parser


def process(args: tuple[str, str, int]) -> None:
    n, v, t = args
    series = f"ans_{v}_{t}"
    path = ROOT / "shown" / series / f"{n}.json"
    if path.exists():
        return
    msg = read(ROOT / "messages" / v / f"{n}.json")
    ui = read(ROOT / "retrieval/B0" / f"{n}.json")["ui"]
    data = dict(id=n, ui=ui, status="error", answer="", attempts=[])
    for attempt in range(2):
        folder = series + ("_retry" if attempt else "")
        data["attempts"].append(folder)
        try:
            raw = chat(folder, msg)
        except ValueError:
            if not (ROOT / "calls" / folder / n / "call.json").exists():
                raise
            break
        try:
            ans = answer_parser.invoke(raw)
        except AnswerFormatError:
            continue
        dump(ROOT / "calls" / folder / n / "parsed.json", ans.model_dump())
        data.update(
            status="ok" if ans.has_evidence else "no_evidence",
            answer=ans.final_answer.strip(),
        )
        break
    dump(path, data)


if __name__ == "__main__":
    split = sys.argv[1]
    cases = read(ROOT / "inputs" / f"{split}.json")
    jobs = [
        (i["id"], v, t)
        for i in cases
        for v in sys.argv[3:]
        for t in range(1, int(sys.argv[2]) + 1)
    ]
    random.Random(6108).shuffle(jobs)
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(process, jobs))
    print(BUDGET.totals())
