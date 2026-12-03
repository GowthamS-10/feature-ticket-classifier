"""Build, clean and split the support ticket dataset. Run: python ticket_pipeline.py"""
import random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
N_UNIQUE = 900
N_DUPLICATES = 60
OUT = Path(__file__).resolve().parent / "data/raw/tickets.csv"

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


def build():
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


LABELS = ["category", "priority"]
ROOT = Path(__file__).resolve().parent


def clean(df):
    df = df.dropna(subset=["text", *LABELS]).copy()
    for col in ["text", *LABELS]:
        df[col] = df[col].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"] != ""]
    # Same text with different labels is ambiguous: drop every copy.
    n_labels = df.groupby("text")[LABELS].nunique()
    conflicting = n_labels[(n_labels > 1).any(axis=1)].index
    df = df[~df["text"].isin(conflicting)]
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def split(df):
    # Stratify on the label pair so both labels stay balanced in every split.
    key = df["category"] + "|" + df["priority"]
    train, rest = train_test_split(df, test_size=0.30, stratify=key, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=key[rest.index],
                                 random_state=SEED)
    return {"train": train, "validation": val, "test": test}


def balance_table(splits, full, label):
    table = pd.DataFrame({"total": full[label].value_counts()})
    table["share"] = (table["total"] / len(full) * 100).round(1).astype(str) + "%"
    for name, part in splits.items():
        table[name] = part[label].value_counts()
    return table


def markdown(table, label):
    head = [label, *table.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in table.iterrows():
        lines.append("| " + " | ".join(map(str, [idx, *row])) + " |")
    return "\n".join(lines)


def prepare():
    raw = pd.read_csv(ROOT / "data/raw/tickets.csv")
    df = clean(raw)
    assert len(df) >= 500, "Need at least 500 tickets after cleaning"
    splits = split(df)

    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(out / f"{name}.csv", index=False)

    texts = [set(p["text"]) for p in splits.values()]
    assert sum(map(len, texts)) == len(set().union(*texts)) == len(df), "Split overlap"

    summary = ["# Dataset summary", "",
               f"- Raw rows: {len(raw)}",
               f"- Removed in cleaning: {len(raw) - len(df)}",
               f"- Clean rows: {len(df)}",
               "- Split rows: " + ", ".join(f"{n} {len(p)}" for n, p in splits.items())]
    for label in LABELS:
        counts = df[label].value_counts()
        summary += ["", f"## Class counts: {label}", "",
                    markdown(balance_table(splits, df, label), label), "",
                    f"Largest / smallest class ratio: {counts.max() / counts.min():.2f}"]
    text = "\n".join(summary) + "\n"
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/dataset_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    build()
    prepare()
