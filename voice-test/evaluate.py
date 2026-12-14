#!/usr/bin/env python3
"""تقييم دقة النسخ الصوتي العربي: WER وCER مع تطبيع عربي.

التطبيع الافتراضي (موثّق الاختيار):
- إزالة التشكيل (الحركات) والتطويل (ـ).
- إزالة علامات الترقيم العربية واللاتينية.
- توحيد الهمزات: أ إ آ -> ا ، ؤ -> و ، ئ -> ي.
- توحيد الألف المقصورة: ى -> ي.
- توحيد التاء المربوطة: ة -> ه.  (اختيار مقصود: محركات النسخ كثيرًا ما تخلط
  بينهما، والفرق لا يغيّر فهم الأمر الصوتي؛ يمكن تعطيله بـ --strict)
- توحيد الأرقام العربية المشرقية (٠١٢٣) إلى غربية (0123).
- خيار --strict: يكتفي بإزالة التشكيل والترقيم دون توحيد الحروف.

الاستخدام:
  python3 evaluate.py results.json            # JSON: [{"id":1,"reference":"...","hypothesis":"..."}]
  python3 evaluate.py results.csv             # CSV بأعمدة id,reference,hypothesis
  python3 evaluate.py --phrases phrases.json results.json
      # النتائج فيها id وhypothesis فقط، والمرجع يُؤخذ من phrases.json
  python3 evaluate.py results.json --out report.md --json-out report.json
"""
import argparse, csv, json, re, sys, unicodedata
from pathlib import Path

DIACRITICS = re.compile(r"[ً-ٰٟـ]")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
HAMZA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و", "ئ": "ي",
                       "ى": "ي", "ة": "ه"})
EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize(text: str, strict: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = DIACRITICS.sub("", text)
    text = PUNCT.sub(" ", text)
    text = text.translate(EASTERN_DIGITS)
    if not strict:
        text = text.translate(HAMZA)
    return " ".join(text.split()).lower()


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer_cer(reference: str, hypothesis: str, strict: bool = False):
    ref, hyp = normalize(reference, strict), normalize(hypothesis, strict)
    ref_w, hyp_w = ref.split(), hyp.split()
    wer = levenshtein(ref_w, hyp_w) / max(len(ref_w), 1)
    ref_c, hyp_c = ref.replace(" ", ""), hyp.replace(" ", "")
    cer = levenshtein(list(ref_c), list(hyp_c)) / max(len(ref_c), 1)
    return wer, cer, ref, hyp


def load_rows(path: Path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("results", [])
    return data


def main():
    ap = argparse.ArgumentParser(description="حساب WER/CER لنتائج النسخ العربي")
    ap.add_argument("results", help="ملف نتائج JSON أو CSV")
    ap.add_argument("--phrases", help="phrases.json لأخذ النص المرجعي بالـ id")
    ap.add_argument("--strict", action="store_true", help="تطبيع صارم بلا توحيد حروف")
    ap.add_argument("--out", help="كتابة تقرير Markdown إلى هذا المسار")
    ap.add_argument("--json-out", help="كتابة تقرير JSON إلى هذا المسار")
    args = ap.parse_args()

    refs = {}
    if args.phrases:
        for p in json.loads(Path(args.phrases).read_text(encoding="utf-8"))["phrases"]:
            refs[str(p["id"])] = p

    rows = load_rows(Path(args.results))
    if not rows:
        print("لا توجد نتائج.", file=sys.stderr); return 1

    per, tot_w_err, tot_w, tot_c_err, tot_c = [], 0, 0, 0, 0
    for r in rows:
        rid = str(r.get("id", ""))
        reference = r.get("reference") or refs.get(rid, {}).get("text", "")
        hypothesis = r.get("hypothesis") or r.get("transcript") or ""
        wer, cer, nref, nhyp = wer_cer(reference, hypothesis, args.strict)
        tot_w_err += levenshtein(nref.split(), nhyp.split()); tot_w += max(len(nref.split()), 1)
        tot_c_err += levenshtein(list(nref.replace(" ", "")), list(nhyp.replace(" ", "")))
        tot_c += max(len(nref.replace(" ", "")), 1)
        per.append({"id": r.get("id"), "category": refs.get(rid, {}).get("category", r.get("category", "")),
                    "dialect": refs.get(rid, {}).get("dialect", r.get("dialect", "")),
                    "reference": reference, "hypothesis": hypothesis,
                    "wer": round(wer, 4), "cer": round(cer, 4),
                    "exact_match": nref == nhyp})

    summary = {"count": len(per), "strict": args.strict,
               "corpus_wer": round(tot_w_err / tot_w, 4),
               "corpus_cer": round(tot_c_err / tot_c, 4),
               "mean_wer": round(sum(p["wer"] for p in per) / len(per), 4),
               "exact_match_rate": round(sum(p["exact_match"] for p in per) / len(per), 4)}

    lines = ["# تقرير تقييم النسخ الصوتي العربي", "",
             f"- عدد العبارات: {summary['count']}",
             f"- WER على المجموعة كاملة: {summary['corpus_wer']:.2%}",
             f"- CER على المجموعة كاملة: {summary['corpus_cer']:.2%}",
             f"- متوسط WER للعبارة: {summary['mean_wer']:.2%}",
             f"- نسبة التطابق التام بعد التطبيع: {summary['exact_match_rate']:.2%}",
             f"- التطبيع: {'صارم' if args.strict else 'قياسي (توحيد همزات/ألف مقصورة/تاء مربوطة)'}", "",
             "| # | اللهجة | المرجع | النسخ | WER | CER |",
             "|---|---|---|---|---|---|"]
    for p in per:
        lines.append(f"| {p['id']} | {p['dialect']} | {p['reference']} | {p['hypothesis']} "
                     f"| {p['wer']:.0%} | {p['cer']:.0%} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"summary": summary, "per_phrase": per}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
