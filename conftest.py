"""
conftest.py — racine du projet
==============================
Ajoute la racine du projet à sys.path afin que les imports
`from backend.xxx import yyy` fonctionnent depuis n'importe
quel répertoire de test, indépendamment de l'endroit où
pytest est lancé.

Aucune modification de l'application, des modèles ML ou des datasets.
"""
import sys
from pathlib import Path

# Racine du projet (là où se trouve ce fichier)
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
