import pandas as pd

# -------------------------------
# STEP 1: LOAD DATASET
# -------------------------------
print("Loading dataset...")
df = pd.read_csv("Train.csv")

# -------------------------------
# STEP 2: RENAME COLUMNS
# -------------------------------
df.rename(columns={
    'Tweet_ID': 'id',
    'tweet': 'text',
    'type': 'label'
}, inplace=True)

# -------------------------------
# STEP 3: CLEAN LABELS
# -------------------------------
df['label'] = df['label'].str.lower()
df['label'] = df['label'].str.replace(" ", "_")

print("\nColumns:", df.columns)

# -------------------------------
# STEP 4: ORIGINAL DISTRIBUTION
# -------------------------------
print("\nOriginal Distribution:\n")
print(df['label'].value_counts())


# -------------------------------
# STEP 5: SMART RELABEL FUNCTION
# -------------------------------
def relabel(text, current_label):
    text = str(text).lower()

    # PHYSICAL
    if any(word in text for word in [
        "beat", "attack", "hit", "injury", "assault", "fight"
    ]):
        return "physical_violence"

    # EMOTIONAL
    elif any(word in text for word in [
        "abuse", "threat", "insult", "harass", "mental", "verbal"
    ]):
        return "emotional_violence"

    # ECONOMIC (SMART)
    elif (
        any(word in text for word in [
            "money", "dowry", "property", "financial",
            "salary", "income", "bank", "loan", "debt"
        ])
        or ("support" in text and any(w in text for w in ["no", "not", "denied", "refused"]))
        or ("control" in text and any(w in text for w in ["money", "finance", "income", "salary"]))
        or any(phrase in text for phrase in [
            "took money", "took salary", "snatched money",
            "forced to give money", "took her earnings"
        ])
    ):
        return "economic_violence"

    # HARMFUL
    elif any(word in text for word in [
        "child marriage", "forced marriage", "tradition", "ritual"
    ]):
        return "harmful_traditional_practice"

    else:
        return current_label


# -------------------------------
# STEP 6: APPLY RELABELING
# -------------------------------
print("\nFixing labels...")

mask = df['label'] == "sexual_violence"

df.loc[mask, 'label'] = df[mask].apply(
    lambda row: relabel(row['text'], row['label']), axis=1
)


# -------------------------------
# STEP 7: LIMIT DOMINANT CLASS
# -------------------------------
print("\nBalancing dataset...")

max_limit = 10000

sv = df[df['label'] == 'sexual_violence'].head(max_limit)
others = df[df['label'] != 'sexual_violence']

df = pd.concat([sv, others])


# -------------------------------
# STEP 8: 🔥 OVERSAMPLE WEAK CLASSES
# -------------------------------
print("\nBoosting weak classes...")

# ECONOMIC BOOST
eco = df[df['label'] == 'economic_violence']
eco_boosted = pd.concat([eco]*5)

# HARMFUL BOOST
harm = df[df['label'] == 'harmful_traditional_practice']
harm_boosted = pd.concat([harm]*5)

df = pd.concat([df, eco_boosted, harm_boosted])


# -------------------------------
# STEP 9: SHUFFLE DATA
# -------------------------------
df = df.sample(frac=1).reset_index(drop=True)


# -------------------------------
# STEP 10: FINAL DISTRIBUTION
# -------------------------------
print("\nFinal Distribution:\n")
print(df['label'].value_counts())


# -------------------------------
# STEP 11: SAVE FILE
# -------------------------------
df.to_csv("Train_fixed.csv", index=False)

print("\n✅ DONE! File saved as 'Train_fixed.csv'")