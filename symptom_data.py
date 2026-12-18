"""Synthetic symptom data for a preliminary illness-likelihood model.

IMPORTANT: there is no real patient data here. Each condition has an assumed
probability of showing each symptom, loosely based on general public-health
descriptions (CDC / NHS style summaries). The model therefore learns *those
assumptions*, not clinical reality. Swap `generate_dataset` for a real,
ethically sourced, labelled dataset before drawing any conclusions.
"""

import numpy as np
import pandas as pd

SYMPTOMS = [
    "fever",
    "high_fever",
    "chills",
    "cough",
    "dry_cough",
    "sore_throat",
    "runny_nose",
    "nasal_congestion",
    "sneezing",
    "itchy_eyes",
    "body_aches",
    "fatigue",
    "headache",
    "nausea",
    "vomiting",
    "diarrhea",
]

# Symptoms that should prompt urgent care advice. They are NOT model features:
# they are too serious to hand to a probabilistic toy model.
RED_FLAGS = [
    "shortness_of_breath",
    "chest_pain",
    "confusion",
    "stiff_neck",
    "blood_in_vomit_or_stool",
    "unable_to_keep_fluids_down",
    "fever_over_3_days",
]

# Condition -> {class prior, per-symptom probability}
CONDITIONS = {
    "common_cold": {
        "prior": 0.35,
        "p": {"runny_nose": .85, "nasal_congestion": .80, "sneezing": .70,
              "sore_throat": .60, "cough": .50, "fatigue": .30, "headache": .20,
              "body_aches": .15, "fever": .10, "chills": .05},
    },
    "influenza": {
        "prior": 0.15,
        "p": {"fever": .85, "high_fever": .50, "chills": .70, "body_aches": .85,
              "fatigue": .85, "headache": .70, "cough": .80, "dry_cough": .60,
              "sore_throat": .40, "runny_nose": .40, "nasal_congestion": .40,
              "sneezing": .20, "nausea": .15},
    },
    "allergic_rhinitis": {
        "prior": 0.20,
        "p": {"sneezing": .90, "itchy_eyes": .80, "runny_nose": .80,
              "nasal_congestion": .70, "headache": .20, "cough": .20,
              "fatigue": .20, "sore_throat": .15},
    },
    "strep_throat": {
        "prior": 0.07,
        "p": {"sore_throat": .95, "fever": .70, "headache": .40, "fatigue": .40,
              "nausea": .25, "body_aches": .30, "chills": .15, "cough": .05,
              "runny_nose": .05},
    },
    "gastroenteritis": {
        "prior": 0.10,
        "p": {"diarrhea": .90, "nausea": .85, "vomiting": .70, "fatigue": .50,
              "fever": .40, "headache": .30, "body_aches": .30, "chills": .25},
    },
    # Catch-all so the model isn't forced to blame one of the five above.
    "other_or_unclear": {
        "prior": 0.13,
        "p": {s: 0.15 for s in SYMPTOMS},
    },
}

BACKGROUND_RATE = 0.03   # chance of any unrelated symptom showing up
MISS_RATE = 0.10         # chance a true symptom goes unreported


def generate_dataset(n_samples: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CONDITIONS)
    priors = np.array([CONDITIONS[c]["prior"] for c in names])
    priors = priors / priors.sum()
    labels = rng.choice(names, size=n_samples, p=priors)

    X = np.zeros((n_samples, len(SYMPTOMS)), dtype=np.int8)
    for cond in names:
        idx = np.where(labels == cond)[0]
        probs = np.array([CONDITIONS[cond]["p"].get(s, BACKGROUND_RATE) for s in SYMPTOMS])
        draws = rng.random((len(idx), len(SYMPTOMS))) < probs
        missed = rng.random(draws.shape) < MISS_RATE
        X[idx] = (draws & ~missed).astype(np.int8)

    df = pd.DataFrame(X, columns=SYMPTOMS)
    # Medical consistency: high fever implies fever; dry cough implies cough.
    df.loc[df["high_fever"] == 1, "fever"] = 1
    df.loc[df["dry_cough"] == 1, "cough"] = 1
    df["condition"] = labels
    return df


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("symptom_data.csv", index=False)
    print(data["condition"].value_counts(normalize=True).round(3))
    print(f"Saved {len(data)} rows to symptom_data.csv")
