"""Generate eval/fixtures/catalog.md: many near-identical policy sections that differ only in id and numbers.

This is the stress test for retrieval: meaning-based search can't tell 'FIN-233' from 'FIN-237', but keyword search can.
Deterministic (fixed seed). Run from the repo root:  .venv/bin/python -m eval.make_catalog
Also appends the matching 'exact-hard' questions to eval/gold_multi.json (replacing any earlier ones).
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 7
DEPTS = {"FIN": "Finance", "HR": "People", "IT": "IT", "OPS": "Operations", "SEC": "Security", "LEG": "Legal"}
TOPICS = ["Vendor Review", "Equipment Loan", "Remote Access", "Document Archiving", "Travel Exception",
          "Training Attendance", "Audit Preparation", "Visitor Registration", "Software Licences", "Budget Transfer"]
ROLES = ["Regional Director", "Compliance Officer", "Head of Department", "Programme Manager", "Controller", "Site Lead"]
ACTIONS = ["file the request", "submit the checklist", "record the decision", "notify the owner", "complete the review"]
TRIGGERS = ["the request date", "the approval date", "the incident date", "the quarter end", "the notice date"]
QUESTIONS = 10
SECTIONS_PER_DEPT = 50   # ~300 near-identical sections -> ~70 chunks, far more than the 12 the vector search keeps


def build() -> tuple[str, list[dict]]:
    rng = random.Random(SEED)
    lines = ["# Meridian Group Policy Catalogue (generated test data)", "",
             "Fictional, machine-generated policies used to stress-test retrieval. Sections are deliberately similar.", ""]
    sections = []
    for dept_code, dept in DEPTS.items():
        for number in rng.sample(range(100, 500), SECTIONS_PER_DEPT):
            topic = rng.choice(TOPICS)
            pid = f"{dept_code}-{number}"
            sec = {"id": pid, "topic": topic, "days": rng.randint(3, 60), "amount": rng.randint(2, 90) * 1000,
                   "role": rng.choice(ROLES), "action": rng.choice(ACTIONS), "trigger": rng.choice(TRIGGERS)}
            sections.append(sec)
            lines += [f"## {pid} {topic}", "",
                      f"Policy {pid} ({topic}) applies to all {dept} staff. The owner must {sec['action']} within "
                      f"{sec['days']} days of {sec['trigger']}. Exceptions to {pid} above ₹{sec['amount']:,} need approval "
                      f"from the {sec['role']}.", ""]
    picks = rng.sample(sections, QUESTIONS)
    gold = [{"question": f"Who must approve exceptions to {s['id']} above ₹{s['amount']:,}?" if i % 2 == 0
             else f"Within how many days must the owner act under policy {s['id']} ({s['topic']})?",
             "doc": "catalog.md", "gold_phrase": f"Exceptions to {s['id']} above" if i % 2 == 0 else f"Policy {s['id']} ({s['topic']}) applies",
             "facts": [[s["role"]]] if i % 2 == 0 else [[f"{s['days']} days", f"{s['days']}"]], "category": "exact-hard"}
            for i, s in enumerate(picks)]
    return "\n".join(lines), gold


def main() -> None:
    text, gold = build()
    (ROOT / "eval/fixtures/catalog.md").write_text(text)
    path = ROOT / "eval/gold_multi.json"
    data = json.loads(path.read_text())
    data["questions"] = [q for q in data["questions"] if q["category"] != "exact-hard"] + gold
    if not any(d["path"].endswith("catalog.md") for d in data["docs"]):
        data["docs"].append({"path": "eval/fixtures/catalog.md", "title": "Meridian Group Policy Catalogue"})
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(f"catalog: {len(text)} chars, {len(gold)} questions")


if __name__ == "__main__":
    main()
