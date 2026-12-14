#!/usr/bin/env python3
"""Evaluate intent_router against the actual Whisper-small transcripts
from the 2026-12-11 smoke test (results/stt-small-samples.json).

Honest scope: the router's lexicon was built knowing these 12 phrases,
so 12/12 here proves the layer absorbs the observed errors, not that it
generalizes. Generalization gets tested on Ahmed's real recordings.
"""
import json
import pathlib

from intent_router import route

EXPECTED = {
    1: "light_on", 2: "ac_off", 3: "reminder", 4: "weather",
    5: "play_music", 6: "general_question", 7: "set_timer",
    8: "prayer_time", 9: "compound_curtains_and_dim",
    10: "shopping_reminder", 11: "news_summary", 12: "stop",
}

here = pathlib.Path(__file__).parent
data = json.loads((here / "results/stt-small-samples.json").read_text("utf-8"))
rows, correct = [], 0
for r in data["rows"]:
    out = route(r["hypothesis"])
    ok = out["intent"] == EXPECTED[r["id"]]
    correct += ok
    rows.append({"id": r["id"], "hypothesis": r["hypothesis"],
                 "expected": EXPECTED[r["id"]], **out, "correct": ok})
    print(f"{r['id']:>2} {'OK ' if ok else 'MISS'} {out['intent']:<28} "
          f"slots={out['slots']}  <- {r['hypothesis']}")

print(f"\nIntent accuracy on Whisper-small transcripts: "
      f"{correct}/{len(rows)} = {correct/len(rows):.0%}  (WER was 16.67%)")
(here / "results/intent-router-small.json").write_text(
    json.dumps({"correct": correct, "total": len(rows), "rows": rows},
               ensure_ascii=False, indent=2), "utf-8")
