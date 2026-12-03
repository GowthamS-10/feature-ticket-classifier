"""Step 1: generate a synthetic, reproducible support-ticket dataset."""
import random
from pathlib import Path
import pandas as pd

SEED = 42
N_UNIQUE = 900
N_DUPLICATES = 60
OUT = Path(__file__).resolve().parents[1] / "data/raw/tickets.csv"

ISSUES = {
    "billing": [
        "I was charged twice for my subscription", "my invoice shows the wrong amount",
        "the refund has not arrived", "my card payment keeps failing",
        "I was billed after cancelling", "the discount code was not applied",
        "I need a tax receipt for last month", "my plan upgrade price looks incorrect"],
    "technical": [
        "the app crashes when I open it", "the page shows a 500 error",
        "file uploads keep timing out", "the dashboard will not load",
        "notifications stopped working", "data sync between devices is broken",
        "the export button does nothing", "search returns no results"],
    "account": [
        "I cannot log in to my account", "the password reset email never arrives",
        "my account has been locked", "I want to change my registered email",
        "two factor codes are rejected", "I need to add a teammate to our workspace",
        "my profile details will not save", "I want to delete my old account"],
    "shipping": [
        "my order has not been delivered", "the tracking number is not updating",
        "the package arrived damaged", "I received the wrong item",
        "I need to change the delivery address", "part of my order is missing",
        "the courier marked it delivered but I do not have it",
        "express shipping took over a week"],
    "general": [
        "I have a question about your features", "do you offer a student plan",
        "where can I find the user guide", "I would like to suggest an improvement",
        "can you tell me your support hours", "is there an option for dark mode",
        "how do I subscribe to product updates", "do you support other languages"],
}
PRIORITY_PHRASES = {
    "high": ["This is urgent.", "We are completely blocked.", "Please fix this immediately.",
             "This is affecting our whole team.", "I need this resolved today."],
    "medium": ["Please look into this soon.", "This is slowing me down.",
               "I would like an update this week.", "It has happened a few times now.",
               "Can someone check this?"],
    "low": ["No rush.", "Whenever you get a chance.", "Just curious.",
            "This is a minor thing.", "Not urgent at all."],
}
PRIORITY_WEIGHTS = {"high": 0.25, "medium": 0.45, "low": 0.30}
OPENERS = ["Hi,", "Hello team,", "Hey,", "Good morning,", "To support,", ""]
CONTEXT = ["", "since yesterday", "since the last update", "for two days",
           "on my phone", "on my laptop", "this morning", "again"]
CLOSERS = ["", "Thanks.", "Thank you.", "Regards.", "Please advise."]


def make_ticket(rng):
    category = rng.choice(list(ISSUES))
    priority = rng.choices(list(PRIORITY_WEIGHTS), list(PRIORITY_WEIGHTS.values()))[0]
    # 10% of tickets use another level's wording, so priority is not trivially separable.
    cue = priority if rng.random() > 0.10 else rng.choice(list(PRIORITY_PHRASES))
    issue = " ".join(filter(None, [rng.choice(ISSUES[category]), rng.choice(CONTEXT)]))
    parts = [rng.choice(OPENERS), issue + ".", rng.choice(PRIORITY_PHRASES[cue]),
             rng.choice(CLOSERS)]
    return {"text": " ".join(filter(None, parts)), "category": category, "priority": priority}


def main():
    rng = random.Random(SEED)
    seen, rows = set(), []
    while len(rows) < N_UNIQUE:
        row = make_ticket(rng)
        if row["text"].lower() not in seen:
            seen.add(row["text"].lower())
            rows.append(row)
    # Add messy duplicates (case and spacing changes) for the cleaning step to remove.
    for row in rng.sample(rows, N_DUPLICATES):
        rows.append({**row, "text": "  " + row["text"].upper() + "   "})
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {len(rows)} raw rows to {OUT}")


if __name__ == "__main__":
    main()