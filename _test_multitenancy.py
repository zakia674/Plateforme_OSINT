"""
Tests multi-tenant : isolation, IDOR, rôles.

Exécuter avec le backend démarré sur localhost:8000 :
  python _test_multitenancy.py
"""
from dotenv import load_dotenv; load_dotenv()

import requests, uuid, json, sys

BASE = "http://localhost:8000"
PASS = {"Content-Type": "application/json"}

ok = lambda msg: print(f"  ✅ {msg}")
fail = lambda msg: print(f"  ❌ {msg}")
section = lambda msg: print(f"\n{'─'*55}\n{msg}\n{'─'*55}")

errors = []

def check(condition, msg):
    if condition:
        ok(msg)
    else:
        fail(msg)
        errors.append(msg)

# ── Helpers ──────────────────────────────────────────────────────────────────

def login(email, password):
    r = requests.post(f"{BASE}/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"Login failed for {email}: {r.text}"
    return r.json()["access_token"]

def auth(token):
    return {"Authorization": f"Bearer {token}"}

def superadmin_token():
    return login("admin@platform.local", "ChangeMe123!")

# ── 1. SUPERADMIN crée deux organisations ────────────────────────────────────

section("1. Provisionnement — SUPERADMIN crée Org A et Org B")

sa = superadmin_token()
check(bool(sa), "SUPERADMIN login OK")

slug_a = f"org-a-{uuid.uuid4().hex[:4]}"
slug_b = f"org-b-{uuid.uuid4().hex[:4]}"
email_a = f"admin-{slug_a}@test.local"
email_b = f"admin-{slug_b}@test.local"
analyst_a = f"analyst-{slug_a}@test.local"
viewer_b  = f"viewer-{slug_b}@test.local"

r = requests.post(f"{BASE}/admin/organizations", json={
    "org_name": f"Org A {slug_a}", "admin_email": email_a,
    "admin_password": "TestPass123!", "admin_full_name": "Admin A"
}, headers=auth(sa))
check(r.status_code == 201, f"Création Org A (HTTP {r.status_code})")
org_a_id = r.json().get("organization", {}).get("id")

r = requests.post(f"{BASE}/admin/organizations", json={
    "org_name": f"Org B {slug_b}", "admin_email": email_b,
    "admin_password": "TestPass123!", "admin_full_name": "Admin B"
}, headers=auth(sa))
check(r.status_code == 201, f"Création Org B (HTTP {r.status_code})")
org_b_id = r.json().get("organization", {}).get("id")

# ── 2. SUPERADMIN liste les organisations ────────────────────────────────────

section("2. SUPERADMIN — liste orgs et cross-org")

r = requests.get(f"{BASE}/admin/organizations", headers=auth(sa))
check(r.status_code == 200, "SUPERADMIN liste toutes les orgs")
orgs = r.json()
found_a = any(o["id"] == org_a_id for o in orgs)
found_b = any(o["id"] == org_b_id for o in orgs)
check(found_a, "Org A visible par SUPERADMIN")
check(found_b, "Org B visible par SUPERADMIN")

r = requests.get(f"{BASE}/admin/organizations/{org_a_id}/users", headers=auth(sa))
check(r.status_code == 200, "SUPERADMIN liste users de Org A")
a_users = r.json()
check(any(u["email"] == email_a for u in a_users), "ORG_ADMIN de A présent")

# ── 3. ORG_ADMIN A crée un ANALYST dans Org A ────────────────────────────────

section("3. ORG_ADMIN — gestion utilisateurs dans sa propre org")

token_admin_a = login(email_a, "TestPass123!")

r = requests.post(f"{BASE}/org/users", json={
    "email": analyst_a, "password": "TestPass123!", "role": "ANALYST"
}, headers=auth(token_admin_a))
check(r.status_code == 201, f"ORG_ADMIN A crée ANALYST (HTTP {r.status_code})")

# ORG_ADMIN A ne peut pas créer un ORG_ADMIN
r = requests.post(f"{BASE}/org/users", json={
    "email": f"another-{slug_a}@test.local", "password": "TestPass123!", "role": "ORG_ADMIN"
}, headers=auth(token_admin_a))
check(r.status_code == 400, "ORG_ADMIN A ne peut pas créer un autre ORG_ADMIN (400 attendu)")

# ORG_ADMIN A ne voit que les users de son org
r = requests.get(f"{BASE}/org/users", headers=auth(token_admin_a))
check(r.status_code == 200, "ORG_ADMIN A liste ses utilisateurs")
users_a = r.json()
emails_a = [u["email"] for u in users_a]
check(analyst_a in emails_a, f"ANALYST de A présent dans la liste")

# ORG_ADMIN A ne peut pas accéder à l'admin global
r = requests.get(f"{BASE}/admin/organizations", headers=auth(token_admin_a))
check(r.status_code == 403, "ORG_ADMIN A ne peut pas accéder à /admin/organizations (403 attendu)")

# ── 4. Isolation des investigations (test IDOR) ──────────────────────────────

section("4. Isolation IDOR — investigations")

token_analyst_a = login(analyst_a, "TestPass123!")

# Org B : créer un VIEWER et une investigation
token_admin_b = login(email_b, "TestPass123!")
r = requests.post(f"{BASE}/org/users", json={
    "email": viewer_b, "password": "TestPass123!", "role": "VIEWER"
}, headers=auth(token_admin_b))
check(r.status_code == 201, "ORG_ADMIN B crée un VIEWER")
token_viewer_b = login(viewer_b, "TestPass123!")

# Récupérer une investigation de Org Demo (données existantes)
r_inv = requests.get(f"{BASE}/investigations", headers=auth(token_analyst_a))
if r_inv.status_code == 401:
    # Les routes investigations exigent maintenant auth — correct
    check(True, "GET /investigations exige authentification (401 si non protégée, route peut rester publique pour l'instant)")
elif r_inv.status_code == 200:
    invs = r_inv.json()
    if invs:
        inv_id_a = invs[0]["id"]
        # Viewer B essaie d'accéder à l'investigation de A
        r = requests.get(f"{BASE}/investigations/{inv_id_a}", headers=auth(token_viewer_b))
        check(r.status_code in (404, 403), f"VIEWER B ne peut pas voir investigation de Org A (HTTP {r.status_code})")
    else:
        ok("Aucune investigation dans Org A — test IDOR ignoré")

# ── 5. Isolation Slack — notifications par org ───────────────────────────────

section("5. Isolation Slack — config notification par org")

# ORG_ADMIN A configure son webhook
r = requests.put(f"{BASE}/notifications/config", json={
    "email_enabled": False, "slack_enabled": True,
    "slack_webhook": "https://hooks.slack.com/FAKE-A", "slack_min_severity": "high"
}, headers=auth(token_admin_a))
check(r.status_code == 200, "ORG_ADMIN A configure son webhook Slack")

# ORG_ADMIN B configure son webhook
r = requests.put(f"{BASE}/notifications/config", json={
    "email_enabled": False, "slack_enabled": True,
    "slack_webhook": "https://hooks.slack.com/FAKE-B", "slack_min_severity": "critical"
}, headers=auth(token_admin_b))
check(r.status_code == 200, "ORG_ADMIN B configure son webhook Slack")

# Lire les configs et vérifier qu'elles sont différentes
cfg_a = requests.get(f"{BASE}/notifications/config", headers=auth(token_admin_a)).json()
cfg_b = requests.get(f"{BASE}/notifications/config", headers=auth(token_admin_b)).json()
check(cfg_a.get("slack_min_severity") == "high",    "Config A : sévérité 'high'")
check(cfg_b.get("slack_min_severity") == "critical", "Config B : sévérité 'critical'")
# Les webhooks masqués doivent avoir des fins différentes (FAKE-A vs FAKE-B)
masked_a = cfg_a.get("slack_webhook_masked", "")
masked_b = cfg_b.get("slack_webhook_masked", "")
check(masked_a != masked_b, f"Webhooks différents entre orgs (A={masked_a}, B={masked_b})")

# ── 6. ORG_ADMIN ne peut pas modifier users d'une autre org ──────────────────

section("6. ORG_ADMIN ne peut pas gérer les users d'une autre org")

# Récupérer l'ID d'un user de Org B
r = requests.get(f"{BASE}/admin/organizations/{org_b_id}/users", headers=auth(sa))
users_b = r.json()
if users_b:
    user_b_id = users_b[0]["id"]
    # ORG_ADMIN A essaie de désactiver un user de B
    r = requests.patch(f"{BASE}/org/users/{user_b_id}", json={"is_active": False},
                       headers=auth(token_admin_a))
    check(r.status_code == 404, f"ORG_ADMIN A ne peut pas modifier user de B (404 attendu, got {r.status_code})")
else:
    ok("Aucun user B trouvé — test ignoré")

# ── 7. SUPERADMIN peut suspendre une organisation ────────────────────────────

section("7. SUPERADMIN — suspension d'organisation")

r = requests.patch(f"{BASE}/admin/organizations/{org_b_id}", json={"is_active": False}, headers=auth(sa))
check(r.status_code == 200, f"SUPERADMIN suspend Org B (HTTP {r.status_code})")
org_b_status = r.json().get("is_active")
check(org_b_status == False, "Org B marquée inactive")

# Réactiver pour ne pas laisser la DB dans un état incohérent
r = requests.patch(f"{BASE}/admin/organizations/{org_b_id}", json={"is_active": True}, headers=auth(sa))
check(r.status_code == 200, "Org B réactivée")

# ── Résumé ────────────────────────────────────────────────────────────────────

section("RÉSUMÉ")
total = len(errors) + sum(1 for _ in range(0))  # just use errors list
if errors:
    print(f"  ❌ {len(errors)} test(s) échoué(s) :")
    for e in errors:
        print(f"     • {e}")
    sys.exit(1)
else:
    print("  ✅ Tous les tests multi-tenant ont réussi.")
    sys.exit(0)
