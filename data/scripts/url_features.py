"""
url_features.py
===============
Définitions déterministes et documentées des 20 features URL — baseline v1.
Ce fichier est la RÉFÉRENCE. Ne pas modifier sans versionner.

Chaque feature est définie avec :
- formule exacte
- ce qui est inclus / exclu
- comportement sur cas limites
"""

from __future__ import annotations
import math
import re
from urllib.parse import urlparse, parse_qs
from typing import Dict, Any

# ── Mots-clés suspects — liste fermée, identique à domain_model.py ────────────
# Source : identique à _SUSPICIOUS_KEYWORDS dans domain_model.py
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "secure", "security", "update", "verify",
    "verification", "account", "banking", "bank", "paypal", "apple", "google",
    "microsoft", "amazon", "support", "helpdesk", "alert", "confirm", "password",
    "recover", "reset", "unlock", "suspend", "validate", "wallet", "crypto",
    "payment", "invoice", "billing", "free", "offer", "prize", "winner",
    "click", "download", "install", "setup", "redirect", "track", "bit",
]

# ── Regex IP dans hostname ─────────────────────────────────────────────────────
_RE_IP_HOST = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)

# ── Regex séquences de chiffres consécutifs ────────────────────────────────────
_RE_DIGIT_SEQ = re.compile(r"\d+")


def _entropy(s: str) -> float:
    """Entropie de Shannon sur les caractères de la chaîne. Retourne 0.0 si vide."""
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return round(-sum((v / n) * math.log2(v / n) for v in freq.values()), 6)


def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Extrait les 20 features déterministes depuis une URL brute.

    Définitions exactes
    -------------------

    len_url          : len(url) — longueur totale de la chaîne URL telle que fournie.
                       Inclut le schéma, l'hôte, le path, le query, le fragment.

    len_hostname     : len(parsed.hostname or "")
                       Hostname extrait par urllib.parse.urlparse().
                       Vide → 0. N'inclut PAS le port.

    len_path         : len(parsed.path or "")
                       Path complet incluant le "/" initial.

    len_query        : len(parsed.query or "")
                       Chaîne de query SANS le "?" initial.
                       Vide → 0.

    num_dots         : url.count(".")
                       Tous les points présents dans l'URL complète (hostname + path + query).

    num_hyphens      : url.count("-")
                       Tous les tirets dans l'URL complète.

    num_digits       : somme(c.isdigit() for c in url)
                       Tous les chiffres 0-9 dans l'URL complète.

    ratio_digits     : num_digits / max(len_url, 1)
                       Proportion de chiffres dans l'URL. Toujours dans [0, 1].

    entropy_url      : entropie de Shannon sur tous les caractères de l'URL.

    entropy_hostname : entropie de Shannon sur tous les caractères du hostname.
                       0.0 si hostname vide.

    num_subdomains   : max(0, len(hostname.split(".")) - 2)
                       Nombre de sous-domaines au-dessus du domaine de 2e niveau.
                       "www.evil.com" → 1, "evil.com" → 0, "a.b.evil.com" → 2.
                       Si hostname est une IP → 0.

    path_depth       : len([p for p in path.split("/") if p])
                       Profondeur du path : nombre de segments non-vides.
                       "/" → 0, "/a/b" → 2.

    num_params       : len(parse_qs(query))
                       Nombre de clés de paramètres distincts dans le query.
                       parse_qs gère les valeurs multiples par clé.

    max_digit_seq    : max longueur d'une séquence de chiffres consécutifs dans l'URL.
                       Calculé sur l'URL complète. 0 si aucun chiffre.

    has_at           : int("@" in url)
                       1 si le caractère "@" est présent n'importe où dans l'URL.

    has_ip_in_url    : int(hostname correspond à une IPv4)
                       Vérifié par regex sur parsed.hostname uniquement (pas le path).
                       Pattern : /^(\d{1,3}\.){3}\d{1,3}$/ avec validation [0-255].

    num_special_chars : nombre de caractères dans l'URL qui ne sont PAS :
                        - alphanumériques (a-z, A-Z, 0-9)
                        - ni dans l'ensemble des caractères structurels URL normaux :
                          : / . - _ ? = & # @ % + ~ !
                        Donc : caractères exclus du décompte = [a-zA-Z0-9:/.\\-_?=&#@%+~!]
                        Tout le reste est compté (ex: {, }, |, ^, [, ], espace, <, >, etc.)

    suspicious_kw_count : somme(kw in url.lower() for kw in SUSPICIOUS_KEYWORDS)
                          Nombre de mots-clés suspects trouvés (chevauchement possible).
                          Recherche sur url.lower() → insensible à la casse.
                          Liste : 36 mots-clés (voir SUSPICIOUS_KEYWORDS ci-dessus).

    len_tld          : longueur du TLD extrait depuis le hostname.
                       TLD = dernier segment après le dernier point du hostname.
                       "example.com" → len("com") = 3.
                       "example.co.uk" → len("uk") = 2  (dernier segment uniquement).
                       Hostname vide ou sans point → 0.

    has_https        : int(parsed.scheme == "https")
                       1 si le schéma est exactement "https", 0 sinon (http, ftp, vide, etc.)
    """
    try:
        parsed   = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        path     = parsed.path     or ""
        query    = parsed.query    or ""
        scheme   = parsed.scheme   or ""
    except Exception:
        # URL non parseable : retourner des zéros
        return {k: 0 for k in _FEATURE_NAMES}

    # ── Calculs ────────────────────────────────────────────────────────────────
    len_url      = len(url)
    len_hostname = len(hostname)
    len_path     = len(path)
    len_query    = len(query)
    num_dots     = url.count(".")
    num_hyphens  = url.count("-")
    num_digits   = sum(c.isdigit() for c in url)
    ratio_digits = num_digits / max(len_url, 1)

    ent_url      = _entropy(url)
    ent_host     = _entropy(hostname)

    parts            = hostname.split(".")
    num_subdomains   = max(0, len(parts) - 2) if len(parts) >= 2 and not _RE_IP_HOST.match(hostname) else 0
    tld              = parts[-1] if len(parts) >= 2 else ""
    len_tld          = len(tld)

    path_segs        = [p for p in path.split("/") if p]
    path_depth       = len(path_segs)
    num_params       = len(parse_qs(query))

    digit_seqs       = _RE_DIGIT_SEQ.findall(url)
    max_digit_seq    = max((len(s) for s in digit_seqs), default=0)

    has_at           = int("@" in url)
    has_ip_in_url    = int(bool(_RE_IP_HOST.match(hostname)))

    # Caractères spéciaux = tout sauf alphanumériques ET caractères structurels URL normaux
    _NORMAL = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:/.\\-_?=&#@%+~!")
    num_special_chars = sum(1 for c in url if c not in _NORMAL)

    url_lower             = url.lower()
    suspicious_kw_count   = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)

    has_https = int(scheme == "https")

    return {
        "len_url"            : len_url,
        "len_hostname"       : len_hostname,
        "len_path"           : len_path,
        "len_query"          : len_query,
        "num_dots"           : num_dots,
        "num_hyphens"        : num_hyphens,
        "num_digits"         : num_digits,
        "ratio_digits"       : round(ratio_digits, 6),
        "entropy_url"        : ent_url,
        "entropy_hostname"   : ent_host,
        "num_subdomains"     : num_subdomains,
        "path_depth"         : path_depth,
        "num_params"         : num_params,
        "max_digit_seq"      : max_digit_seq,
        "has_at"             : has_at,
        "has_ip_in_url"      : has_ip_in_url,
        "num_special_chars"  : num_special_chars,
        "suspicious_kw_count": suspicious_kw_count,
        "len_tld"            : len_tld,
        "has_https"          : has_https,
    }


# Liste ordonnée des 20 features — ordre figé pour la baseline v1
FEATURE_NAMES_V1 = [
    "len_url", "len_hostname", "len_path", "len_query",
    "num_dots", "num_hyphens", "num_digits", "ratio_digits",
    "entropy_url", "entropy_hostname",
    "num_subdomains", "path_depth", "num_params", "max_digit_seq",
    "has_at", "has_ip_in_url", "num_special_chars", "suspicious_kw_count",
    "len_tld", "has_https",
]

# Alias interne
_FEATURE_NAMES = FEATURE_NAMES_V1
