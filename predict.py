"""Command-line symptom checker (preliminary insight only, not a diagnosis).

Examples:
    python predict.py fever cough "body aches" fatigue
    python predict.py --list
    python predict.py                      # interactive prompt
"""

import argparse
import difflib
import sys

import joblib
import numpy as np

from symptom_data import RED_FLAGS

DISCLAIMER = (
    "This is a statistical estimate from a simple model trained on synthetic data. "
    "It is NOT a medical diagnosis. If you are worried, or symptoms are severe or "
    "getting worse, contact a doctor or local health service."
)


def normalise(text: str) -> str:
    return text.strip().lower().replace("-", "_").replace(" ", "_")


def parse_symptoms(raw, known):
    chosen, red, unknown = [], [], []
    for item in raw:
        for part in item.split(","):
            if not part.strip():
                continue
            s = normalise(part)
            if s in known:
                chosen.append(s)
            elif s in RED_FLAGS:
                red.append(s)
            else:
                unknown.append(s)
    return sorted(set(chosen)), sorted(set(red)), unknown


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symptoms", nargs="*", help="symptoms you currently have")
    ap.add_argument("--list", action="store_true", help="show recognised symptoms")
    ap.add_argument("--model", default="model.joblib")
    args = ap.parse_args()

    try:
        bundle = joblib.load(args.model)
    except FileNotFoundError:
        sys.exit(f"{args.model} not found. Run `python train.py` first.")
    model, known, classes = bundle["model"], bundle["symptoms"], bundle["classes"]

    if args.list:
        print("Recognised symptoms:\n  " + "\n  ".join(known))
        print("\nUrgent warning signs (trigger a safety message):\n  " + "\n  ".join(RED_FLAGS))
        return

    raw = args.symptoms or [input("Symptoms (comma-separated): ")]
    chosen, red, unknown = parse_symptoms(raw, known)

    for u in unknown:
        hint = difflib.get_close_matches(u, known + RED_FLAGS, n=1)
        print(f"! Unrecognised symptom '{u}'" + (f" - did you mean '{hint[0]}'?" if hint else ""))

    if red:
        print("\n*** URGENT: " + ", ".join(red).replace("_", " ") + " can signal a serious "
              "problem. Seek medical care promptly rather than relying on this tool. ***")

    if not chosen:
        print("\nNo recognised symptoms entered; nothing to estimate.")
        print("\n" + DISCLAIMER)
        return

    x = np.array([[1 if s in chosen else 0 for s in known]])
    proba = model.predict_proba(x)[0]

    print("\nSymptoms used: " + ", ".join(chosen).replace("_", " "))
    print("\nEstimated likelihood:")
    for idx in np.argsort(proba)[::-1]:
        bar = "#" * int(round(proba[idx] * 30))
        print(f"  {classes[idx].replace('_', ' '):20s} {proba[idx]*100:5.1f}%  {bar}")

    if proba.max() < 0.5:
        print("\nNo single condition stands out; the symptoms you gave are fairly non-specific.")
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
