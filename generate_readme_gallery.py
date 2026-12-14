
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "docs" / "screenshots"
README = ROOT / "README.md"

START = "<!-- SCREENSHOTS:START -->"
END = "<!-- SCREENSHOTS:END -->"

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Dossier introuvable : {IMAGE_DIR}")

images = sorted(
    (
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ),
    key=lambda p: p.name.lower()
)

if not images:
    raise ValueError("Aucune capture d'écran trouvée.")

cells = []

for image in images:
    title = image.stem.replace("_", " ").replace("-", " ").title()
    relative_path = image.relative_to(ROOT).as_posix()

    cells.append(
        '<td width="50%" align="center" valign="top">\n'
        f'<strong>{escape(title)}</strong><br><br>\n'
        f'<img src="{escape(relative_path, quote=True)}" '
        f'alt="{escape(title, quote=True)}" width="100%">\n'
        '</td>'
    )

rows = []

for i in range(0, len(cells), 2):
    row = cells[i:i + 2]

    if len(row) == 1:
        row.append('<td width="50%"></td>')

    rows.append(
        '<tr>\n' + '\n'.join(row) + '\n</tr>'
    )

gallery = (
    START + "\n"
    + '<table width="100%">\n'
    + '\n'.join(rows)
    + '\n</table>\n'
    + END
)

content = README.read_text(encoding="utf-8")

if START not in content or END not in content:
    raise ValueError(
        "Marqueurs SCREENSHOTS introuvables dans README.md"
    )

before, remainder = content.split(START, 1)
_, after = remainder.split(END, 1)

README.write_text(
    before + gallery + after,
    encoding="utf-8"
)

print(f"Galerie mise à jour : {len(images)} image(s).")
