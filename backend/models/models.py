"""
SQLAlchemy models for OSINT Platform — Multi-Tenant Edition
"""
from sqlalchemy import Column, String, Float, DateTime, JSON, ForeignKey, Integer, Text, Boolean, Index
from sqlalchemy.dialects.postgresql import UUID
from datetime import datetime
import uuid
from backend.models.database import Base


# ---------------------------------------------------------------------------
# Multi-tenant foundations
# ---------------------------------------------------------------------------

class Organization(Base):
    """Entreprise cliente. Toutes les données métier sont scopées par org_id."""

    __tablename__ = "organizations"

    id         = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name       = Column(String(255), nullable=False, unique=True)
    slug       = Column(String(100), nullable=True, unique=True)   # ex: "acme-corp"
    is_active  = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<Organization(id={self.id}, name={self.name!r})>"


class User(Base):
    """
    Compte utilisateur.

    Rôles (hiérarchie stricte) :
      SUPERADMIN — opérateur plateforme, pas lié à une organisation
      ORG_ADMIN  — admin d'une organisation (création/gestion utilisateurs)
      ANALYST    — peut créer des investigations, monitorer
      VIEWER     — lecture seule

    SUPERADMIN → organization_id = NULL
    Tous les autres → organization_id obligatoire
    """

    __tablename__ = "users"

    id              = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email           = Column(String(255), nullable=False, unique=True, index=True)
    hashed_password = Column(Text, nullable=False)
    full_name       = Column(String(255), nullable=True)
    role            = Column(String(20), nullable=False, default="VIEWER")
    # NULL pour SUPERADMIN, obligatoire pour les autres
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)
    last_login_at   = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_users_org_role", "organization_id", "role"),
    )

    def __repr__(self):
        return f"<User(email={self.email!r}, role={self.role}, org={self.organization_id})>"


# ---------------------------------------------------------------------------
# Core models — organization_id on all tenant-scoped tables
# ---------------------------------------------------------------------------

class Investigation(Base):
    """Modèle pour une investigation OSINT"""

    __tablename__ = 'investigations'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    target_type = Column(String(50), nullable=False)
    target_value = Column(String(255), nullable=False)
    target_normalized = Column(String(255), nullable=True, index=True)
    status = Column(String(50), default='pending')
    risk_score = Column(Float, default=0.0)
    risk_level = Column(String(20), nullable=True)
    ai_analysis = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("ix_investigations_org_created", "organization_id", "created_at"),
    )

    def __repr__(self):
        return f"<Investigation(id={self.id}, target={self.target_value}, status={self.status})>"


class CollectedData(Base):
    """Données collectées par les scrapers — hérite de l'organisation via investigation_id."""

    __tablename__ = 'collected_data'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=False)
    source = Column(String(100), nullable=False)
    data_type = Column(String(50))
    raw_data = Column(JSON)
    processed_data = Column(JSON)
    risk_level = Column(String(20))
    ai_confidence = Column(Float)
    collected_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<CollectedData(id={self.id}, source={self.source}, risk={self.risk_level})>"


class Alert(Base):
    """Alertes générées automatiquement — scopées par investigation donc par org."""

    __tablename__ = 'alerts'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=False)
    severity = Column(String(20), nullable=False)
    alert_type = Column(String(100), nullable=False)
    title = Column(String(255), nullable=False)
    description = Column(Text)
    evidence = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<Alert(id={self.id}, severity={self.severity}, type={self.alert_type})>"


class TargetHistory(Base):
    """Historique des investigations par cible normalisée, par organisation."""

    __tablename__ = 'target_history'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id    = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    target_normalized  = Column(String(255), nullable=False)
    target_type        = Column(String(50), nullable=False)
    first_seen_at      = Column(DateTime, default=datetime.utcnow)
    last_seen_at       = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    investigation_count = Column(Integer, default=0)

    __table_args__ = (
        # Unicité par (org, target) — chaque org a son propre historique
        Index("uq_target_history_org_target", "organization_id", "target_normalized", unique=True),
    )

    def __repr__(self):
        return f"<TargetHistory(target={self.target_normalized}, count={self.investigation_count})>"


class MonitoredTarget(Base):
    """Cibles sous surveillance automatique, scopées par organisation."""

    __tablename__ = 'monitored_targets'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id    = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    target_normalized  = Column(String(255), nullable=False)
    target_type        = Column(String(50), nullable=False)
    target_value       = Column(String(255), nullable=False)
    status             = Column(String(20), nullable=False, default='active')
    check_interval_hours = Column(Integer, nullable=False, default=24)
    last_checked_at    = Column(DateTime, nullable=True)
    next_check_at      = Column(DateTime, nullable=True)
    baseline_score     = Column(Float, nullable=True)
    last_score         = Column(Float, nullable=True)
    last_investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=True)
    activated_at       = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        # Unicité par (org, target_normalized)
        Index("uq_monitored_target_org", "organization_id", "target_normalized", unique=True),
    )

    def __repr__(self):
        return f"<MonitoredTarget(target={self.target_value}, status={self.status})>"


class MonitoringAlert(Base):
    """Alertes générées par le monitoring automatique."""

    __tablename__ = 'monitoring_alerts'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id     = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    monitored_target_id = Column(UUID(as_uuid=True), ForeignKey('monitored_targets.id'), nullable=False)
    investigation_id    = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=True)
    severity     = Column(String(20), nullable=False)
    event_type   = Column(String(50), nullable=False)
    title        = Column(String(255), nullable=False)
    description  = Column(Text, nullable=True)
    previous_score = Column(Float, nullable=True)
    current_score  = Column(Float, nullable=True)
    previous_level = Column(String(20), nullable=True)
    current_level  = Column(String(20), nullable=True)
    is_read        = Column(Boolean, default=False)
    notified_channels = Column(JSON, nullable=True)
    created_at     = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<MonitoringAlert(severity={self.severity}, event={self.event_type})>"


class IocRelation(Base):
    """Relations entre IOC — scopées par organisation."""

    __tablename__ = 'ioc_relations'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id  = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=False)
    source_ioc   = Column(String(255), nullable=False)
    source_type  = Column(String(50), nullable=False)
    target_ioc   = Column(String(255), nullable=False)
    target_type  = Column(String(50), nullable=False)
    relation_type = Column(String(100), nullable=False)
    osint_source = Column(String(100), nullable=False)
    created_at   = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<IocRelation({self.source_ioc} --{self.relation_type}--> {self.target_ioc})>"


class IocNode(Base):
    """Nœud du graphe IOC — scopé par organisation."""

    __tablename__ = 'ioc_nodes'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    value       = Column(String(512), nullable=False, index=True)
    node_type   = Column(String(20), nullable=False)
    risk_level  = Column(String(20), nullable=True)
    risk_score  = Column(Float, nullable=True)
    last_investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=True)
    asn          = Column(String(20), nullable=True, index=True)
    org          = Column(String(255), nullable=True)
    score_source = Column(String(20), nullable=True, default="seed")  # seed | propagated | unknown
    first_seen_at = Column(DateTime, default=datetime.utcnow)
    last_seen_at  = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        # Unicité par (org, value) — les mêmes IOC peuvent exister dans plusieurs orgs
        Index("uq_ioc_node_org_value", "organization_id", "value", unique=True),
    )

    def __repr__(self):
        return f"<IocNode({self.node_type}:{self.value} level={self.risk_level})>"


class IocEdge(Base):
    """Arête du graphe IOC."""

    __tablename__ = 'ioc_edges'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_node_id = Column(UUID(as_uuid=True), ForeignKey('ioc_nodes.id', ondelete='CASCADE'),
                            nullable=False, index=True)
    target_node_id = Column(UUID(as_uuid=True), ForeignKey('ioc_nodes.id', ondelete='CASCADE'),
                            nullable=False, index=True)
    relation_type    = Column(String(100), nullable=False)
    source_data      = Column(String(100), nullable=False)
    investigation_id = Column(UUID(as_uuid=True), ForeignKey('investigations.id'), nullable=True)
    discovered_at    = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("uq_ioc_edge",
              "source_node_id", "target_node_id", "relation_type", "source_data",
              unique=True),
    )

    def __repr__(self):
        return f"<IocEdge({self.source_node_id} --{self.relation_type}--> {self.target_node_id})>"


class NotificationConfig(Base):
    """Configuration des notifications — une par organisation."""

    __tablename__ = 'notification_configs'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"),
                             nullable=True, unique=True, index=True)
    # Email
    email_enabled     = Column(Boolean, default=False)
    email_address     = Column(String(255), nullable=True)
    smtp_host         = Column(String(255), nullable=True)
    smtp_port         = Column(Integer, default=587)
    smtp_user         = Column(String(255), nullable=True)
    smtp_password_enc = Column(Text, nullable=True)
    # Slack
    slack_enabled     = Column(Boolean, default=False)
    slack_webhook_enc = Column(Text, nullable=True)
    slack_min_severity = Column(String(20), default='critical')
    # Rapport périodique
    report_enabled       = Column(Boolean, default=False)
    report_frequency     = Column(String(20), default='weekly')
    report_slack_enabled = Column(Boolean, default=False)
    last_report_date     = Column(DateTime, nullable=True)
    # Audit
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<NotificationConfig(org={self.organization_id}, email={self.email_enabled}, slack={self.slack_enabled})>"


class InvitationToken(Base):
    """Token d'invitation envoyé par email pour activer un compte ORG_ADMIN."""

    __tablename__ = "invitation_tokens"

    id         = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    token      = Column(String(128), nullable=False, unique=True, index=True)
    user_id    = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    org_id     = Column(UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    used_at    = Column(DateTime, nullable=True)   # NULL = pas encore utilisé
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<InvitationToken(user={self.user_id}, used={self.used_at is not None})>"


class ActionPlanItem(Base):
    """Suivi persistant des actions du plan opérationnel, par investigation."""

    __tablename__ = "action_plan_items"

    id               = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    investigation_id = Column(UUID(as_uuid=True), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True)
    organization_id  = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    item_index       = Column(Integer, nullable=False)          # index dans la liste recommandations LLM
    status           = Column(String(20), nullable=False, default="todo")  # todo | en_cours | terminé
    updated_at       = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    updated_by       = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)

    __table_args__ = (
        Index("uq_action_plan_inv_idx", "investigation_id", "item_index", unique=True),
    )

    def __repr__(self):
        return f"<ActionPlanItem(inv={self.investigation_id}, idx={self.item_index}, status={self.status})>"


class DemoRequest(Base):
    """Demandes de démo soumises depuis la page vitrine publique."""

    __tablename__ = "demo_requests"

    id         = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name       = Column(String(255), nullable=False)
    company    = Column(String(255), nullable=False)
    email      = Column(String(255), nullable=False)
    message    = Column(Text, nullable=True)
    status     = Column(String(20), nullable=False, default="nouveau")  # nouveau | traité
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<DemoRequest(email={self.email!r}, company={self.company!r}, status={self.status!r})>"


class OsintCache(Base):
    """Cache TTL OSINT — partagé entre toutes les organisations (optimisation coût API)."""

    __tablename__ = "osint_cache"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    target      = Column(String(512), nullable=False)
    target_type = Column(String(50), nullable=False)
    source      = Column(String(100), nullable=False)
    result_json = Column(JSON, nullable=True)
    fetched_at  = Column(DateTime, nullable=False, default=datetime.utcnow)
    expires_at  = Column(DateTime, nullable=False)
    status      = Column(String(20), nullable=False, default="fresh")
    created_at  = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at  = Column(DateTime, nullable=False,
                         default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("uq_osint_cache_target_source", "target", "target_type", "source", unique=True),
        Index("ix_osint_cache_expires_at", "expires_at"),
    )

    def __repr__(self) -> str:
        return (f"<OsintCache(target={self.target!r}, source={self.source!r}, "
                f"status={self.status!r})>")


class MonitoringReportSnapshot(Base):
    """Snapshot agrégé par rapport de monitoring, par organisation."""

    __tablename__ = "monitoring_report_snapshots"

    id           = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(UUID(as_uuid=True), ForeignKey("organizations.id"), nullable=True, index=True)
    report_id    = Column(String(40), nullable=False, unique=True)
    generated_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    period_start = Column(DateTime, nullable=True)
    period_end   = Column(DateTime, nullable=False)
    count_critical = Column(Integer, default=0)
    count_high     = Column(Integer, default=0)
    count_medium   = Column(Integer, default=0)
    count_low      = Column(Integer, default=0)
    count_unknown  = Column(Integer, default=0)
    total_targets  = Column(Integer, default=0)
    avg_score      = Column(Float, nullable=True)
    escalation_count = Column(Integer, default=0)
    alert_count      = Column(Integer, default=0)
    new_target_count = Column(Integer, default=0)

    __table_args__ = (
        Index("ix_monitoring_snapshots_generated_at", "generated_at"),
    )

    def __repr__(self) -> str:
        return f"<MonitoringReportSnapshot(id={self.report_id}, org={self.organization_id})>"
