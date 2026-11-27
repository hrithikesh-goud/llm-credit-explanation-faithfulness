# Feature names and code meanings (Groemping 2019 code table).
# Check these against data/codetable.txt.

ENGLISH = {
    "laufkont": "checking account status", "laufzeit": "loan duration",
    "moral": "credit history", "verw": "loan purpose", "hoehe": "credit amount",
    "sparkont": "savings", "beszeit": "employment duration",
    "rate": "installment rate", "famges": "personal status and sex",
    "buerge": "other debtors or guarantors", "wohnzeit": "years at residence",
    "verm": "property", "alter": "age", "weitkred": "other installment plans",
    "wohn": "housing", "bishkred": "number of existing credits", "beruf": "job",
    "pers": "people liable", "telef": "telephone", "gastarb": "foreign worker",
}

CODES = {
    "laufkont": {1: "no checking account", 2: "balance below 0 DM",
                 3: "balance 0 to 200 DM", 4: "balance 200 DM or more / salary account"},
    "moral": {0: "delays in paying off in the past", 1: "critical account / other credits elsewhere",
              2: "no credits taken / all paid back duly", 3: "existing credits paid back duly till now",
              4: "all credits at this bank paid back duly"},
    "verw": {0: "other", 1: "new car", 2: "used car", 3: "furniture/equipment",
             4: "radio/television", 5: "domestic appliances", 6: "repairs",
             7: "education", 8: "vacation", 9: "retraining", 10: "business"},
    "sparkont": {1: "unknown / no savings account", 2: "below 100 DM",
                 3: "100 to 500 DM", 4: "500 to 1000 DM", 5: "1000 DM or more"},
    "beszeit": {1: "unemployed", 2: "less than 1 year", 3: "1 to 4 years",
                4: "4 to 7 years", 5: "7 years or more"},
    "rate": {1: "35% or more of income", 2: "25% to 35% of income",
             3: "20% to 25% of income", 4: "less than 20% of income"},
    "famges": {1: "male, divorced/separated", 2: "female non-single or male single",
               3: "male, married/widowed", 4: "female, single"},
    "buerge": {1: "none", 2: "co-applicant", 3: "guarantor"},
    "wohnzeit": {1: "less than 1 year", 2: "1 to 4 years", 3: "4 to 7 years", 4: "7 years or more"},
    "verm": {1: "unknown / no property", 2: "car or other", 3: "building society savings / life insurance",
             4: "real estate"},
    "weitkred": {1: "bank", 2: "stores", 3: "none"},
    "wohn": {1: "for free", 2: "rent", 3: "own"},
    "bishkred": {1: "1", 2: "2 or 3", 3: "4 or 5", 4: "6 or more"},
    "beruf": {1: "unemployed / unskilled non-resident", 2: "unskilled resident",
              3: "skilled employee / official", 4: "manager / self-employed / highly qualified"},
    "pers": {1: "3 or more", 2: "0 to 2"},
    "telef": {1: "no", 2: "yes, registered under the customer's name"},
    "gastarb": {1: "yes", 2: "no"},
}

def describe(row):
    """Turn one applicant's row of codes into readable lines for the LLM."""
    lines = []
    for col, name in ENGLISH.items():
        v = int(row[col])
        if col == "laufzeit":
            text = f"{v} months"
        elif col == "hoehe":
            text = f"{v} DM"
        elif col == "alter":
            text = f"{v} years"
        else:
            text = CODES[col].get(v, f"code {v}")
        lines.append(f"- {name}: {text}")
    return "\n".join(lines)