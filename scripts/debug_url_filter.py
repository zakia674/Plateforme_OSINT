import pandas as pd

df = pd.read_csv('data/datasets/dataset_osint.csv', dtype=str)

all_targets = set(df["target"].str.strip())
ben_urls = df[(df["target_type"]=="url") & (df["label"]=="0")]["target"].str.strip().tolist()

print("Sample benignes dans dataset:")
for u in ben_urls[:5]:
    print(repr(u))

print()
candidate = "https://gtld-servers.net/"
print(f"Candidat construit : {repr(candidate)}")
print(f"Dans all_targets   : {candidate in all_targets}")

# Verifier le load_existing_targets
existing = set(zip(
    df["target_type"].str.strip(),
    df["target"].str.strip()
))
print(f"Dans existing (tuple) : {('url', candidate) in existing}")

# Afficher ce que _load_existing_targets retourne pour une URL
sample_check = [
    ("url", "https://gtld-servers.net/"),
    ("url", "https://cloudflare.com/"),
    ("url", "https://google.com/"),
    ("url", "https://reddit.com/"),
]
print()
print("Presence dans _load_existing_targets :")
for tt, tgt in sample_check:
    in_existing = (tt, tgt) in existing
    print(f"  ({tt!r}, {tgt!r}) => {in_existing}")
