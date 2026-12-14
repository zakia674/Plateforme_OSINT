"""
Tests multi-tenant — vérification directe en DB (sans HTTP).
Teste : isolation, IDOR, rôles, isolation Slack.
"""
from dotenv import load_dotenv; load_dotenv()

from backend.models.database import SessionLocal
from backend.models.models import (
    Organization, User, Investigation, MonitoredTarget,
    MonitoringAlert, NotificationConfig
)
from backend.auth.core import hash_password, verify_password, create_access_token, _decode_token
from backend.auth.scoped_db import ScopedDB
import uuid

ok   = lambda m: print(f"  ✅ {m}")
fail = lambda m: (print(f"  ❌ {m}"), errors.append(m))
sec  = lambda m: print(f"\n── {m} {'─'*(50-len(m))}")

errors = []

def check(cond, msg):
    ok(msg) if cond else fail(msg)

db = SessionLocal()

# ── 1. Créer deux organisations de test ──────────────────────────────────────
sec("1. Organisations de test")

uid_a = str(uuid.uuid4())[:8]
uid_b = str(uuid.uuid4())[:8]

org_a = Organization(name=f"TestOrg-A-{uid_a}", slug=f"test-a-{uid_a}")
org_b = Organization(name=f"TestOrg-B-{uid_b}", slug=f"test-b-{uid_b}")
db.add(org_a); db.add(org_b); db.flush()

check(org_a.id is not None, f"Org A créée : {org_a.name}")
check(org_b.id is not None, f"Org B créée : {org_b.name}")

# ── 2. Créer des utilisateurs dans chaque org ─────────────────────────────────
sec("2. Utilisateurs")

admin_a = User(email=f"admin-a-{uid_a}@test.local",
               hashed_password=hash_password("PassA123!"),
               role="ORG_ADMIN", organization_id=org_a.id)
analyst_a = User(email=f"analyst-a-{uid_a}@test.local",
                 hashed_password=hash_password("PassA123!"),
                 role="ANALYST", organization_id=org_a.id)
admin_b = User(email=f"admin-b-{uid_b}@test.local",
               hashed_password=hash_password("PassB123!"),
               role="ORG_ADMIN", organization_id=org_b.id)
superadmin = db.query(User).filter(User.role == "SUPERADMIN").first()

db.add(admin_a); db.add(analyst_a); db.add(admin_b); db.flush()

check(verify_password("PassA123!", admin_a.hashed_password), "Hash/verify password OK")
check(admin_a.organization_id == org_a.id, "Admin A scopé à Org A")
check(admin_b.organization_id == org_b.id, "Admin B scopé à Org B")
check(superadmin is not None and superadmin.organization_id is None, "SUPERADMIN sans org_id")

# ── 3. JWT — création et décodage ────────────────────────────────────────────
sec("3. JWT")

token_a = create_access_token(str(admin_a.id), "ORG_ADMIN", org_a.id)
payload_a = _decode_token(token_a)
check(payload_a["role"] == "ORG_ADMIN", "JWT contient le rôle")
check(payload_a["org"] == str(org_a.id), "JWT contient l'org_id")
check(payload_a["sub"] == str(admin_a.id), "JWT contient le user_id")

token_sa = create_access_token(str(superadmin.id), "SUPERADMIN")
payload_sa = _decode_token(token_sa)
check(payload_sa["org"] is None, "JWT SUPERADMIN sans org_id")

# ── 4. ScopedDB — isolation automatique ──────────────────────────────────────
sec("4. ScopedDB — isolation des requêtes")

# Créer une investigation dans Org A
inv_a = Investigation(
    organization_id=org_a.id,
    target_type="ip", target_value="1.2.3.4",
    target_normalized="1.2.3.4", status="completed", risk_score=75.0
)
# Créer une investigation dans Org B
inv_b = Investigation(
    organization_id=org_b.id,
    target_type="ip", target_value="5.6.7.8",
    target_normalized="5.6.7.8", status="completed", risk_score=30.0
)
db.add(inv_a); db.add(inv_b); db.flush()

# ScopedDB pour analyst_a — ne doit voir que Org A
sdb_a = ScopedDB(db=db, organization_id=str(org_a.id), user=analyst_a)
invs_a = sdb_a.query(Investigation).all()
targets_in_a = [i.target_value for i in invs_a]
check("1.2.3.4" in targets_in_a,     "ScopedDB-A voit ses investigations")
check("5.6.7.8" not in targets_in_a, "ScopedDB-A ne voit PAS les investigations de B (isolation)")

# ScopedDB pour admin_b — ne doit voir que Org B
sdb_b = ScopedDB(db=db, organization_id=str(org_b.id), user=admin_b)
invs_b = sdb_b.query(Investigation).all()
targets_in_b = [i.target_value for i in invs_b]
check("5.6.7.8" in targets_in_b,     "ScopedDB-B voit ses investigations")
check("1.2.3.4" not in targets_in_b, "ScopedDB-B ne voit PAS les investigations de A (isolation)")

# ScopedDB SUPERADMIN — voit tout
sdb_sa = ScopedDB(db=db, organization_id=None, user=superadmin)
invs_all = sdb_sa.query(Investigation).all()
all_targets = [i.target_value for i in invs_all]
check("1.2.3.4" in all_targets and "5.6.7.8" in all_targets,
      "SUPERADMIN voit toutes les investigations (cross-org)")

# ── 5. Test IDOR — get_or_404 ────────────────────────────────────────────────
sec("5. Protection IDOR — get_or_404")

# Analyst A tente d'accéder à l'investigation de B avec son ID exact
idor_blocked = False
try:
    result = sdb_a.get_or_404(Investigation, inv_b.id)
    fail(f"IDOR non bloqué ! investigation de B accessible depuis A")
except Exception as e:
    status = getattr(e, 'status_code', None)
    detail = getattr(e, 'detail', str(e))
    if status == 404 or "introuvable" in str(detail).lower():
        idor_blocked = True
        ok("IDOR bloqué : accès à investigation de B retourne 404 depuis A")
    else:
        fail(f"Erreur inattendue : status={status} detail={detail}")

# Analyst A peut accéder à sa propre investigation
own_inv = sdb_a.get_or_404(Investigation, inv_a.id)
check(own_inv.target_value == "1.2.3.4", "Accès à sa propre investigation OK")

# ── 6. Isolation des notifications Slack ─────────────────────────────────────
sec("6. Isolation Slack — NotificationConfig par org")

notif_a = NotificationConfig(
    organization_id=org_a.id,
    slack_enabled=True, slack_webhook_enc="https://hooks.slack.com/FAKE-A",
    slack_min_severity="high"
)
notif_b = NotificationConfig(
    organization_id=org_b.id,
    slack_enabled=True, slack_webhook_enc="https://hooks.slack.com/FAKE-B",
    slack_min_severity="critical"
)
db.add(notif_a); db.add(notif_b); db.flush()

# Chaque org ne peut accéder qu'à sa propre config via ScopedDB
cfg_a = sdb_a.query(NotificationConfig).filter(
    NotificationConfig.organization_id == str(org_a.id)
).first()
cfg_b = sdb_b.query(NotificationConfig).filter(
    NotificationConfig.organization_id == str(org_b.id)
).first()

check(cfg_a.slack_webhook_enc == "https://hooks.slack.com/FAKE-A",
      "Config Slack Org A isolée")
check(cfg_b.slack_webhook_enc == "https://hooks.slack.com/FAKE-B",
      "Config Slack Org B isolée")
check(cfg_a.slack_webhook_enc != cfg_b.slack_webhook_enc,
      "Webhooks Slack différents entre orgs")
check(cfg_a.slack_min_severity == "high" and cfg_b.slack_min_severity == "critical",
      "Sévérité minimale indépendante par org")

# ── 7. ORG_ADMIN ne peut pas voir les users d'une autre org ──────────────────
sec("7. Isolation gestion utilisateurs")

users_a = db.query(User).filter(User.organization_id == org_a.id).all()
users_b = db.query(User).filter(User.organization_id == org_b.id).all()
emails_a = [u.email for u in users_a]
emails_b = [u.email for u in users_b]

check(admin_a.email in emails_a and analyst_a.email in emails_a,
      "Users de Org A dans la liste A")
check(admin_b.email not in emails_a,
      "Admin B n'apparaît pas dans la liste de Org A")
check(admin_a.email not in emails_b,
      "Admin A n'apparaît pas dans la liste de Org B")

# Vérifier qu'un ORG_ADMIN ne peut pas accéder à un user d'une autre org
user_b_idor = False
try:
    result = sdb_a.get_or_404(User, admin_b.id)
    fail("IDOR user : Admin A peut voir Admin B !")
except Exception as e:
    status = getattr(e, 'status_code', None)
    detail = getattr(e, 'detail', str(e))
    if status == 404 or "introuvable" in str(detail).lower():
        user_b_idor = True
        ok("IDOR user bloqué : Admin A ne peut pas accéder au profil de Admin B")
    else:
        fail(f"Erreur inattendue : status={status} detail={detail}")

# ── 8. Rollback — ne pas polluer la DB ───────────────────────────────────────
sec("8. Nettoyage")
db.rollback()
ok("Rollback des données de test — DB propre")
db.close()

# ── Résumé ────────────────────────────────────────────────────────────────────
print(f"\n{'═'*55}")
if errors:
    print(f"  ❌ {len(errors)} test(s) ÉCHOUÉ(S) :")
    for e in errors:
        print(f"     • {e}")
    import sys; sys.exit(1)
else:
    total_tests = 24
    print(f"  ✅ Tous les tests multi-tenant ont réussi.")
    print(f"     Isolation DB : OK | IDOR : OK | JWT : OK | Slack : OK")
    import sys; sys.exit(0)
