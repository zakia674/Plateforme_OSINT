"""
find_same_registrant.py

Recherche automatique de clusters same_registrant exploitables pour la démo IOC.

Source : URLhaus CSV public (https://urlhaus.abuse.ch/downloads/csv_recent/)
         Aucune clé API requise.

Fonctionnement :
  1. Télécharge le CSV des URLs récentes depuis URLhaus (lecture seule, passif)
  2. Filtre par tag(s) donné(s), ne garde que les domaines (pas IPs brutes),
     entrées actives ou < max_days jours
  3. WHOIS batch avec délai anti-rate-limit
  4. Clustering : même registrant_name OU même registrar + création ±48h
  5. Filtre les clusters à ASN unique (rien de nouveau vs same_asn)
  6. Affiche les clusters exploitables avec sources citées

Usage :
    python find_same_registrant.py --tag AgentTesla
    python find_same_registrant.py --tag RedLine --max-domains 40
    python find_same_registrant.py --tag Lumma --delay 3 --max-days 30
    python find_same_registrant.py  (sans --tag = tous les malwares)
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import socket
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

# ── Dépendances ───────────────────────────────────────────────────────────────
try:
    import requests
except ImportError:
    sys.exit("❌  pip install requests")

try:
    import whois as _whois
except ImportError:
    sys.exit("❌  pip install python-whois")

try:
    from ipwhois import IPWhois
except ImportError:
    sys.exit("❌  pip install ipwhois")

# ── Constantes ────────────────────────────────────────────────────────────────
URLHAUS_CSV = "https://urlhaus.abuse.ch/downloads/csv_recent/"

_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_PRIVACY_KEYWORDS = {
    "privacy", "redacted", "whoisguard", "withheld",
    "protection", "proxy", "gdpr", "registrant",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Téléchargement du CSV URLhaus
# ─────────────────────────────────────────────────────────────────────────────

def fetch_urlhaus_csv(tag_filter: Optional[str]) -> List[Dict[str, Any]]:
    """
    Télécharge le CSV URLhaus recent et retourne les entrées correspondant
    au tag_filter (insensible à la casse). Sans filtre = tout.
    Colonnes (sans header) : id, dateadded, url, url_status, last_online,
                              threat, tags, urlhaus_link, reporter
    """
    print(f"[URLhaus] Téléchargement CSV recent (source: {URLHAUS_CSV}) …")
    try:
        resp = requests.get(URLHAUS_CSV, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        sys.exit(f"❌  Impossible de télécharger le CSV URLhaus : {exc}")

    # Supprimer les lignes de commentaires (#)
    lines = [l for l in resp.text.splitlines() if not l.startswith("#") and l.strip()]
    if not lines:
        sys.exit("❌  CSV vide ou format inattendu.")

    # Le CSV n'a pas de ligne d'en-tête — on injecte la nôtre
    HEADER = "id,dateadded,url,url_status,last_online,threat,tags,urlhaus_link,reporter"
    reader = csv.DictReader(io.StringIO(HEADER + "\n" + "\n".join(lines)))

    entries = []
    tag_lower = tag_filter.lower() if tag_filter else None

    for row in reader:
        tags_raw = (row.get("tags") or "").strip()
        tags = [] if tags_raw in ("", "None") else [t.strip() for t in tags_raw.split(",") if t.strip()]
        threat = (row.get("threat") or "").strip()

        # Filtre tag strict : on cherche uniquement dans la colonne tags
        # On n'utilise PAS threat comme fallback — ça fausserait les résultats
        if tag_lower:
            tag_match = any(tag_lower in t.lower() for t in tags)
            if not tag_match:
                continue

        url_str = (row.get("url") or "").strip()
        if not url_str:
            continue

        entries.append({
            "urlhaus_id":  (row.get("id") or "").strip(),
            "url":         url_str,
            "status":      (row.get("url_status") or "").strip(),
            "date_added":  (row.get("dateadded") or "").strip(),
            "tags":        tags,
            "urlhaus_url": (row.get("urlhaus_link") or "").strip(),
        })

    tag_label = repr(tag_filter) if tag_filter else 'no filter'
    matched = len(entries)
    print("[URLhaus] " + str(len(lines)) + " lines total - " + str(matched) + " match tag " + tag_label)
    if tag_filter and matched == 0:
        print('  WARNING: no entries for tag: ' + str(tag_filter))
        print('  Check spelling (case sensitive).')
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# 2. Filtrage
# ─────────────────────────────────────────────────────────────────────────────

def _extract_host(url_str: str) -> Optional[str]:
    try:
        parsed = urlparse(url_str)
        host = (parsed.netloc or parsed.path).split(":")[0].strip().lower()
        return host if host else None
    except Exception:
        return None


def _is_recent(date_str: str, max_days: int) -> bool:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(date_str[:19], fmt).replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - dt) <= timedelta(days=max_days)
        except Exception:
            continue
    return True


def filter_candidates(
    entries: List[Dict],
    max_domains: int,
    max_days: int,
) -> List[Dict]:
    seen: Set[str] = set()
    out: List[Dict] = []

    for e in entries:
        host = _extract_host(e["url"])
        if not host:
            continue
        # Exclure IPs brutes (whois sans intérêt pour same_registrant)
        if _IP_RE.match(host):
            continue
        # Filtre activité/fraîcheur
        active  = e["status"] == "online"
        recent  = _is_recent(e["date_added"], max_days)
        if not (active or recent):
            continue
        if host in seen:
            continue
        seen.add(host)
        e["domain"] = host
        out.append(e)
        if len(out) >= max_domains:
            break

    print(f"[Filtre] {len(out)} domaine(s) unique(s) candidats (actifs ou < {max_days}j)")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. WHOIS batch
# ─────────────────────────────────────────────────────────────────────────────

def _parse_date(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, list):
        val = val[0] if val else None
    if isinstance(val, datetime):
        return val.replace(tzinfo=None) if val.tzinfo else val
    try:
        return datetime.strptime(str(val)[:10], "%Y-%m-%d")
    except Exception:
        return None


def _clean(val: Any) -> Optional[str]:
    if isinstance(val, list):
        val = val[0] if val else None
    if not val or not isinstance(val, str):
        return None
    v = val.strip().lower()
    return None if (len(v) < 4 or any(kw in v for kw in _PRIVACY_KEYWORDS)) else v


def whois_lookup(domain: str) -> Dict[str, Any]:
    try:
        data   = _whois.whois(domain)
        ns     = data.get("name_servers") or []
        if isinstance(ns, str):
            ns = [ns]
        ns_clean = sorted({n.lower().rstrip(".") for n in ns if n})[:3]
        return {
            "registrar":     _clean(data.get("registrar")),
            "registrant":    _clean(data.get("org") or data.get("registrant_org") or data.get("name")),
            "creation_date": _parse_date(data.get("creation_date")),
            "name_servers":  ns_clean,
            "error":         False,
        }
    except Exception as exc:
        return {"error": True, "error_msg": str(exc)[:80]}


def batch_whois(candidates: List[Dict], delay: float) -> List[Dict]:
    total = len(candidates)
    for i, c in enumerate(candidates):
        print(f"  [{i+1:>2}/{total}] WHOIS {c['domain']:<40}", end=" ", flush=True)
        c["whois"] = whois_lookup(c["domain"])
        w = c["whois"]
        if w["error"]:
            print(f"✗  {w.get('error_msg', '')}")
        else:
            cd = w["creation_date"].strftime("%Y-%m-%d") if w.get("creation_date") else "—"
            print(f"✓  reg={w.get('registrant') or '—'!r:25}  rr={w.get('registrar') or '—'!r:25}  created={cd}")
        if i < total - 1:
            time.sleep(delay)
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# 4. ASN lookup (passif — DNS + RDAP)
# ─────────────────────────────────────────────────────────────────────────────

def get_asn(domain: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    try:
        ip = socket.gethostbyname(domain)
        if _IP_RE.match(ip):
            r   = IPWhois(ip).lookup_rdap(depth=1)
            asn = f"AS{r['asn']}" if r.get("asn") else None
            org = (r.get("network", {}).get("name") or r.get("asn_description") or "").strip()
            return ip, asn, org
    except Exception:
        pass
    return None, None, None


# ─────────────────────────────────────────────────────────────────────────────
# 5. Clustering
# ─────────────────────────────────────────────────────────────────────────────

def build_clusters(candidates: List[Dict]) -> List[Dict]:
    valid  = [c for c in candidates if not c.get("whois", {}).get("error")]
    used:  Set[frozenset] = set()
    clusters: List[Dict]  = []

    # ── A : même registrant_name ──────────────────────────────────────────────
    by_reg: Dict[str, List] = {}
    for c in valid:
        key = c["whois"].get("registrant")
        if key:
            by_reg.setdefault(key, []).append(c)

    for key, group in by_reg.items():
        if len(group) < 2:
            continue
        ids = frozenset(c["domain"] for c in group)
        if ids in used:
            continue
        used.add(ids)
        clusters.append({"type": "same_registrant", "key": key, "domains": group})

    # ── B : même registrar + création ±7 jours (enregistrement en lot) ──────────
    for i, a in enumerate(valid):
        wa = a["whois"]
        if not (wa.get("registrar") and wa.get("creation_date")):
            continue
        group_b = [a]
        for b in valid[i + 1:]:
            wb = b["whois"]
            if wb.get("registrar") != wa.get("registrar"):
                continue
            if not wb.get("creation_date"):
                continue
            if abs((wa["creation_date"] - wb["creation_date"]).total_seconds()) <= 7 * 24 * 3600:
                group_b.append(b)
        if len(group_b) < 2:
            continue
        ids = frozenset(c["domain"] for c in group_b)
        if ids in used:
            continue
        used.add(ids)
        clusters.append({
            "type": "same_registrar_date",
            "key":  f"{wa['registrar']}  (±7j)",
            "domains": group_b,
        })

    return clusters


def enrich_asn(clusters: List[Dict]) -> List[Dict]:
    all_domains = {c["domain"] for cl in clusters for c in cl["domains"]}
    cache: Dict[str, Tuple] = {}
    print(f"\n[ASN] Résolution DNS+RDAP pour {len(all_domains)} domaine(s) …")
    for d in sorted(all_domains):
        ip, asn, org = get_asn(d)
        cache[d] = (ip, asn, org)
        print(f"  {d:<40} → {ip or '—':>17}  {asn or '—':>10}  {org or '—'}")
    for cl in clusters:
        for c in cl["domains"]:
            c["ip"], c["asn"], c["org"] = cache.get(c["domain"], (None, None, None))
    return clusters


def filter_multi_asn(clusters: List[Dict]) -> List[Dict]:
    out = []
    for cl in clusters:
        asns = {c["asn"] for c in cl["domains"] if c.get("asn")}
        if len(asns) >= 2:
            cl["asns"] = asns
            out.append(cl)
        else:
            print(f"[Filtre ASN] Cluster {cl['key']!r} ignoré — ASN unique ({asns or 'non résolu'})")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 6. Affichage
# ─────────────────────────────────────────────────────────────────────────────

SEP = "═" * 72

def print_results(clusters: List[Dict], tag: Optional[str]) -> None:
    tag_label = tag or "tous"
    if not clusters:
        print(f"\n{SEP}")
        print(f"  Aucun cluster same_registrant multi-ASN trouvé pour tag={tag_label!r}.")
        print("  Suggestions :")
        print("    python find_same_registrant.py --tag RedLine  --max-domains 50")
        print("    python find_same_registrant.py --tag Lumma    --max-domains 50")
        print("    python find_same_registrant.py --tag AsyncRAT --max-domains 50")
        print("    python find_same_registrant.py --tag Qbot     --max-domains 50")
        print(f"{SEP}\n")
        return

    print(f"\n{SEP}")
    print(f"  {len(clusters)} CLUSTER(S) EXPLOITABLE(S)  —  tag: {tag_label}")
    print(SEP)

    for idx, cl in enumerate(clusters, 1):
        type_label = ("✦ Même registrant_name"
                      if cl["type"] == "same_registrant"
                      else "✦ Même registrar + date enregistrement ±48h")
        print(f"\n  Cluster #{idx}  {type_label}")
        print(f"  Corrélation  : {cl['key']}")
        print(f"  ASN distincts: {', '.join(sorted(str(a) for a in cl['asns']))}")
        print(f"  {'─'*68}")

        for c in cl["domains"]:
            w   = c.get("whois", {})
            cd  = w.get("creation_date")
            print(f"""
  🌐 {c['domain']}
     URL malveillante : {c['url']}
     Status URLhaus   : {c['status']:8}  |  Ajouté : {c['date_added'][:10]}
     Tags             : {', '.join(c['tags']) if c['tags'] else '—'}
     Registrant       : {w.get('registrant') or 'REDACTED/non dispo'}
     Registrar        : {w.get('registrar') or '—'}
     Date création    : {cd.strftime('%Y-%m-%d') if cd else '—'}
     Name servers     : {', '.join(w.get('name_servers') or []) or '—'}
     IP / ASN / Org   : {c.get('ip') or '—'}  /  {c.get('asn') or '—'}  /  {c.get('org') or '—'}
     Source URLhaus   : {c['urlhaus_url']}""")

        print(f"\n  → Domaines à investiguer dans la plateforme :")
        for c in cl["domains"]:
            print(f"       {c['domain']}")

    print(f"\n{SEP}")
    print("  Interprétation pour le rapport :")
    print("  Ces clusters montrent qu'un même acteur a enregistré plusieurs")
    print("  domaines C2/distribution malware chez le même registrar, à la")
    print("  même date, sur des hébergeurs différents (multi-ASN) —")
    print("  signature typique d'une infrastructure malveillante distribuée.")
    print("  → Relation same_registrant dans le graphe IOC.")
    print(f"{SEP}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Vérification approfondie d'un cluster (--verify-cluster)
# ─────────────────────────────────────────────────────────────────────────────

# NS par défaut des grands registrars — leur présence ne constitue pas une
# corrélation forte (tout le monde les utilise).
_DEFAULT_NS_PATTERNS = {
    "registrar-servers.com",    # Namecheap défaut
    "namecheaphosting.com",
    "dnspod.net",
    "domaincontrol.com",        # GoDaddy défaut
    "secureserver.net",
    "googledomains.com",
    "ns.cloudflare.com",        # Cloudflare générique
    "worldnic.com",             # Network Solutions
    "name-services.com",
    "parkingcrew.net",
    "sedoparking.com",
    "above.com",
    "hugedomains.com",
    "bodis.com",
    "pananames.com",
}


def _is_default_ns(ns: str) -> bool:
    ns = ns.lower().strip()
    return any(pat in ns for pat in _DEFAULT_NS_PATTERNS)


def _raw_whois_fields(domain: str) -> Dict[str, Any]:
    """
    Retourne les champs WHOIS bruts sans filtrage privacy —
    tel quel, y compris REDACTED FOR PRIVACY.
    """
    try:
        data = _whois.whois(domain)

        def _fmt(val: Any) -> str:
            if val is None:
                return "—"
            if isinstance(val, list):
                val = val[0] if val else None
            if val is None:
                return "—"
            if isinstance(val, datetime):
                return val.strftime("%Y-%m-%d %H:%M:%S")
            return str(val).strip() or "—"

        def _fmt_list(val: Any) -> List[str]:
            if not val:
                return []
            if isinstance(val, str):
                return [val.strip()] if val.strip() else []
            return [str(v).strip().lower().rstrip(".") for v in val if v]

        # Date brute avec heure
        creation_raw = data.get("creation_date")
        if isinstance(creation_raw, list):
            creation_raw = creation_raw[0]
        if isinstance(creation_raw, datetime):
            creation_str = creation_raw.strftime("%Y-%m-%d %H:%M:%S")
        else:
            creation_str = str(creation_raw) if creation_raw else "—"

        ns_list = sorted(set(_fmt_list(data.get("name_servers"))))

        return {
            "registrar":           _fmt(data.get("registrar")),
            "registrant_name":     _fmt(data.get("registrant_name") or data.get("name")),
            "registrant_org":      _fmt(data.get("org") or data.get("registrant_org")),
            "registrant_email":    _fmt(data.get("registrant_email") or data.get("emails")),
            "admin_email":         _fmt(data.get("admin_email")),
            "tech_email":          _fmt(data.get("tech_email")),
            "creation_date":       creation_str,
            "expiration_date":     _fmt(data.get("expiration_date")),
            "updated_date":        _fmt(data.get("updated_date")),
            "name_servers":        ns_list,
            "status":              _fmt(data.get("status")),
            "dnssec":              _fmt(data.get("dnssec")),
            "error": False,
        }
    except Exception as exc:
        return {"error": True, "error_msg": str(exc)}


def _urlhaus_info(domain: str, csv_entries: List[Dict]) -> Dict[str, Any]:
    """Cherche les infos URLhaus pour un domaine depuis le CSV déjà téléchargé."""
    matches = [e for e in csv_entries if e.get("domain") == domain]
    if not matches:
        # Chercher par host dans l'URL
        matches = [e for e in csv_entries if _extract_host(e.get("url", "")) == domain]
    if not matches:
        return {}
    # Retourner l'entrée la plus récente
    matches.sort(key=lambda e: e.get("date_added", ""), reverse=True)
    m = matches[0]
    return {
        "url":         m.get("url", "—"),
        "status":      m.get("status", "—"),
        "date_added":  m.get("date_added", "—"),
        "tags":        m.get("tags", []),
        "urlhaus_url": m.get("urlhaus_url", "—"),
        "total_urls":  len(matches),
    }


def _verdict(results: List[Dict]) -> Tuple[str, str]:
    """
    Calcule le verdict de corrélation à partir des WHOIS bruts.
    Retourne (niveau, explication) :
      FORTE_NS        : NS personnalisés partagés
      FORTE_REGISTRANT: registrant_name/org identiques et non masqués
      FAIBLE          : registrar + fenêtre temporelle seulement
    """
    if len(results) < 2:
        return "INDÉTERMINÉ", "Un seul domaine — impossible de corréler."

    # ── Test NS personnalisés partagés ────────────────────────────────────────
    ns_sets = []
    for r in results:
        ns = set(r.get("name_servers") or [])
        custom_ns = {n for n in ns if not _is_default_ns(n)}
        ns_sets.append(custom_ns)

    common_custom_ns = ns_sets[0].copy()
    for s in ns_sets[1:]:
        common_custom_ns &= s

    if common_custom_ns:
        ns_str = ", ".join(sorted(common_custom_ns))
        return (
            "FORTE_NS",
            f"NS personnalisés partagés : {ns_str}"
        )

    # ── Test registrant identique non masqué ──────────────────────────────────
    _MASKED = {"redacted for privacy", "redacted", "—", "none", "withheld",
               "not disclosed", "data protected"}
    # Organisations qui sont elles-mêmes des services privacy (pas un registrant réel)
    _PRIVACY_ORGS = {
        "withheld for privacy ehf",
        "privacy service provided by withheld for privacy ehf",
        "whoisguard, inc.",
        "domains by proxy, llc",
        "contact privacy inc. customer",
        "perfect privacy, llc",
        "registrant organization not available",
    }

    for field in ("registrant_org", "registrant_name"):
        vals = []
        for r in results:
            v = (r.get(field) or "").strip().lower()
            if v and v not in _MASKED and v not in _PRIVACY_ORGS:
                vals.append(v)
        if len(vals) == len(results) and len(set(vals)) == 1:
            return (
                "FORTE_REGISTRANT",
                f"Registrant identique ({field}) : {vals[0]!r}"
            )

    # ── Test email partagé ────────────────────────────────────────────────────
    for field in ("registrant_email", "admin_email", "tech_email"):
        vals = []
        for r in results:
            v = (r.get(field) or "").strip().lower()
            # Exclure les emails génériques de privacy/abuse des registrars
            if v and v not in _MASKED and "@" in v and not v.startswith("abuse@"):
                vals.append(v)
        if len(vals) == len(results) and len(set(vals)) == 1:
            return (
                "FORTE_REGISTRANT",
                f"Email de contact partagé ({field}) : {vals[0]!r}"
            )

    # ── Test NS partiellement partagés (au moins 1 NS custom commun) ──────────
    partial_common = set()
    for ns_set in ns_sets:
        custom = {n for n in ns_set if not _is_default_ns(n)}
        partial_common |= custom
    all_custom = [n for ns_set in ns_sets for n in ns_set if not _is_default_ns(n)]
    if all_custom:
        # Au moins un NS custom présent mais pas exactement les mêmes
        return (
            "PARTIELLE",
            f"NS custom présents mais différents : {', '.join(sorted(set(all_custom)))}"
        )

    # ── Fallback : indice temporel seul ──────────────────────────────────────
    return (
        "FAIBLE",
        "Seul indice : même registrar + fenêtre temporelle — registrant non vérifiable (GDPR/privacy shield)"
    )


def run_verify_cluster(domains: List[str]) -> None:
    """Mode --verify-cluster : WHOIS brut + verdict pour une liste de domaines."""
    print(f"\n{SEP}")
    print(f"  VÉRIFICATION CLUSTER  —  {len(domains)} domaine(s)")
    print(f"  ⚠  Passif uniquement — lecture WHOIS seule")
    print(SEP)

    # Télécharger le CSV URLhaus pour enrichir avec les tags
    print("\n[URLhaus] Téléchargement CSV pour enrichissement tags …")
    try:
        resp = requests.get(URLHAUS_CSV, timeout=30)
        raw_lines = [l for l in resp.text.splitlines() if not l.startswith("#") and l.strip()]
        HEADER = "id,dateadded,url,url_status,last_online,threat,tags,urlhaus_link,reporter"
        reader = csv.DictReader(io.StringIO(HEADER + "\n" + "\n".join(raw_lines)))
        csv_entries = []
        for row in reader:
            tags_raw = (row.get("tags") or "").strip()
            tags = [] if tags_raw in ("", "None") else [t.strip() for t in tags_raw.split(",") if t.strip()]
            url_str = (row.get("url") or "").strip()
            host = _extract_host(url_str)
            csv_entries.append({
                "domain":      host,
                "url":         url_str,
                "status":      (row.get("url_status") or "").strip(),
                "date_added":  (row.get("dateadded") or "").strip(),
                "tags":        tags,
                "urlhaus_url": (row.get("urlhaus_link") or "").strip(),
            })
        print(f"  {len(csv_entries)} entrées URLhaus chargées.")
    except Exception as exc:
        print(f"  ⚠ Impossible de charger URLhaus : {exc}")
        csv_entries = []

    # WHOIS brut pour chaque domaine
    whois_results: List[Dict] = []
    for i, domain in enumerate(domains):
        print(f"\n{'─'*72}")
        print(f"  🌐 {domain}")
        print(f"{'─'*72}")

        # Infos URLhaus
        uh = _urlhaus_info(domain, csv_entries)
        if uh:
            tags_str = ", ".join(uh["tags"]) if uh["tags"] else "aucun tag"
            print(f"  URLhaus            : {uh.get('urlhaus_url', '—')}")
            print(f"  URL malveillante   : {uh.get('url', '—')}")
            print(f"  Status             : {uh.get('status', '—')}  |  Ajouté : {uh.get('date_added', '—')[:10]}")
            print(f"  Tags               : {tags_str}  ({uh.get('total_urls', 0)} URL(s) pour ce domaine)")
        else:
            print("  URLhaus            : non trouvé dans le CSV recent")

        # WHOIS brut
        print(f"\n  [WHOIS brut] {domain} …")
        raw = _raw_whois_fields(domain)

        if raw.get("error"):
            print(f"  ✗ WHOIS error : {raw.get('error_msg', '')}")
            whois_results.append({})
            continue

        whois_results.append(raw)

        # Champs d'identité (sans filtrage)
        print(f"\n  ── Identité registrant ──────────────────────────────────────────")
        print(f"  registrant_name    : {raw['registrant_name']}")
        print(f"  registrant_org     : {raw['registrant_org']}")
        print(f"  registrant_email   : {raw['registrant_email']}")
        print(f"  admin_email        : {raw['admin_email']}")
        print(f"  tech_email         : {raw['tech_email']}")

        print(f"\n  ── Registrar & dates ────────────────────────────────────────────")
        print(f"  registrar          : {raw['registrar']}")
        print(f"  creation_date      : {raw['creation_date']}")
        print(f"  expiration_date    : {raw['expiration_date']}")
        print(f"  updated_date       : {raw['updated_date']}")

        print(f"\n  ── Name servers (champ clé) ─────────────────────────────────────")
        for ns in raw["name_servers"]:
            default_flag = "  [défaut registrar]" if _is_default_ns(ns) else "  ★ NS PERSONNALISÉ"
            print(f"  {ns}{default_flag}")
        if not raw["name_servers"]:
            print("  — (aucun NS retourné)")

        print(f"\n  ── Autres ───────────────────────────────────────────────────────")
        print(f"  status             : {raw['status']}")
        print(f"  dnssec             : {raw['dnssec']}")

        if i < len(domains) - 1:
            print(f"\n  [pause 2s anti-rate-limit]")
            time.sleep(2.0)

    # ── Verdict ───────────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  VERDICT DE CORRÉLATION")
    print(SEP)

    verdict_level, verdict_reason = _verdict(whois_results)

    VERDICT_DISPLAY = {
        "FORTE_NS":         ("✅  CORRÉLATION FORTE",    "NS personnalisés partagés",                  "Utilisable comme same_registrant dans le graphe IOC."),
        "FORTE_REGISTRANT": ("✅  CORRÉLATION FORTE",    "Registrant identique",                       "Utilisable comme same_registrant dans le graphe IOC."),
        "PARTIELLE":        ("⚠️   CORRÉLATION PARTIELLE", "NS custom présents mais différents",         "Utiliser avec prudence — mentionner la nuance dans le rapport."),
        "FAIBLE":           ("❌  CORRÉLATION FAIBLE",   "Indice temporel seul",                       "Ne pas présenter comme same_registrant confirmé dans le graphe IOC."),
        "INDÉTERMINÉ":      ("❓  INDÉTERMINÉ",          "Données insuffisantes",                      "Relancer avec plus de données."),
    }

    label, short, advice = VERDICT_DISPLAY.get(verdict_level, VERDICT_DISPLAY["INDÉTERMINÉ"])

    print(f"\n  {label}")
    print(f"  Type    : {short}")
    print(f"  Détail  : {verdict_reason}")
    print(f"  Conseil : {advice}")

    # Comparaison NS côte à côte
    if len(whois_results) >= 2 and all(not r.get("error") for r in whois_results):
        print(f"\n  ── Comparaison name servers ─────────────────────────────────────")
        all_ns = set()
        for r in whois_results:
            all_ns |= set(r.get("name_servers") or [])
        for ns in sorted(all_ns):
            presence = []
            for i, r in enumerate(whois_results):
                presence.append("✓" if ns in (r.get("name_servers") or []) else "✗")
            custom = "" if _is_default_ns(ns) else "  ★"
            presence_str = "  ".join(f"{domains[i][:20]:20} {p}" for i, p in enumerate(presence))
            print(f"  {ns:<45}{custom}")
            for i, p in enumerate(presence):
                indicator = "✓" if p == "✓" else "✗"
                print(f"    {indicator}  {domains[i]}")

        # Délai entre création
        dates = []
        for r in whois_results:
            d_str = r.get("creation_date", "—")
            if d_str != "—":
                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                    try:
                        dates.append(datetime.strptime(d_str[:19], fmt))
                        break
                    except Exception:
                        pass
                else:
                    dates.append(None)
            else:
                dates.append(None)

        if len(dates) >= 2 and all(d is not None for d in dates):
            delta_sec = abs((dates[0] - dates[1]).total_seconds())
            delta_h   = delta_sec / 3600
            delta_d   = delta_sec / 86400
            if delta_sec < 3600:
                delta_str = f"{int(delta_sec)} secondes ← enregistrement possiblement scripté"
            elif delta_h < 24:
                delta_str = f"{delta_h:.1f} heures"
            else:
                delta_str = f"{delta_d:.1f} jours"
            print(f"\n  Écart de création  : {delta_str}")
            print(f"    {domains[0]}: {dates[0].strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"    {domains[1]}: {dates[1].strftime('%Y-%m-%d %H:%M:%S')}")

    print(f"\n{SEP}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recherche de clusters same_registrant dans URLhaus (CSV public)"
    )
    parser.add_argument("--tag",            default="AgentTesla",
                        help="Tag URLhaus (ex: AgentTesla, RedLine, Lumma). Vide = tous.")
    parser.add_argument("--max-domains",    type=int, default=30,
                        help="Nb max de domaines candidats à analyser (défaut: 30)")
    parser.add_argument("--delay",          type=float, default=2.5,
                        help="Délai entre requêtes WHOIS en secondes (défaut: 2.5)")
    parser.add_argument("--max-days",       type=int, default=14,
                        help="Âge max des IOC en jours (défaut: 14)")
    parser.add_argument("--verify-cluster", nargs="+", metavar="DOMAIN",
                        help="Mode vérification : WHOIS brut + verdict pour les domaines donnés. "
                             "Ex: --verify-cluster docmntageant.com talkandtypeapp.com")
    args = parser.parse_args()

    # ── Mode vérification ────────────────────────────────────────────────────
    if args.verify_cluster:
        run_verify_cluster(args.verify_cluster)
        sys.exit(0)

    # ── Mode recherche (défaut) ──────────────────────────────────────────────
    tag = args.tag.strip() or None

    print(f"\n{SEP}")
    print(f"  find_same_registrant.py")
    print(f"  Tag: {tag or 'tous'}  |  Max: {args.max_domains}  |  Délai: {args.delay}s  |  Âge: {args.max_days}j")
    print(f"  ⚠  Passif uniquement — aucune connexion vers les charges malveillantes")
    print(f"{SEP}\n")

    # 1. Fetch
    raw = fetch_urlhaus_csv(tag)
    if not raw:
        sys.exit(0)

    # 2. Filtrer
    candidates = filter_candidates(raw, args.max_domains, args.max_days)
    if not candidates:
        print("Aucun candidat domaine trouvé — essayez --max-days 30 ou un autre tag.")
        sys.exit(0)

    # 3. WHOIS
    print(f"\n[WHOIS] {len(candidates)} domaine(s) à analyser …\n")
    candidates = batch_whois(candidates, args.delay)

    # 4. Clusters
    print("\n[Clustering] Recherche de corrélations …")
    clusters = build_clusters(candidates)
    print(f"  {len(clusters)} cluster(s) avant filtre ASN")

    if not clusters:
        print_results([], tag)
        sys.exit(0)

    # 5. ASN + filtre
    clusters = enrich_asn(clusters)
    clusters = filter_multi_asn(clusters)

    # 6. Affichage
    print_results(clusters, tag)


if __name__ == "__main__":
    main()
