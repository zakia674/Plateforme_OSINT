"""
backend/services/monitoring_scheduler.py

Scheduler APScheduler pour le monitoring automatique multi-cibles.

Flux par cible :
  OSINT → Feature Engineering → XGBoost → Risk Score → SHAP → LLM
  → Comparaison historique → Détection événement → Notification

Règles :
  - Chaque cible est analysée indépendamment (erreur isolée).
  - Une erreur sur une cible ne bloque JAMAIS les autres.
  - Le pipeline ML utilisé est IDENTIQUE aux investigations manuelles.
  - replace_existing=True pour éviter les doublons APScheduler au restart.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional
import uuid

logger = logging.getLogger(__name__)

_scheduler_instance: Optional["MonitoringScheduler"] = None


def get_scheduler() -> "MonitoringScheduler":
    """Singleton du scheduler."""
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = MonitoringScheduler()
    return _scheduler_instance


def _risk_level_from_score(score: float) -> str:
    if score >= 75:
        return "CRITICAL"
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


class MonitoringScheduler:
    """Gère les jobs APScheduler pour la surveillance périodique des cibles."""

    def __init__(self):
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            self._scheduler = BackgroundScheduler(
                job_defaults={"misfire_grace_time": 3600, "coalesce": True}
            )
        except ImportError:
            logger.error(
                "[Scheduler] APScheduler non installé. Exécutez : pip install apscheduler"
            )
            self._scheduler = None

    def start(self) -> None:
        """Démarre le scheduler et charge les cibles actives depuis la DB."""
        if not self._scheduler:
            return
        if not self._scheduler.running:
            self._scheduler.start()
            logger.info("[Scheduler] Démarré.")
        self._load_active_targets()
        self._schedule_report_job()

    def _load_active_targets(self) -> None:
        """Charge les cibles actives depuis la DB et enregistre leurs jobs."""
        try:
            from backend.models.database import SessionLocal
            from backend.models.models import MonitoredTarget

            db = SessionLocal()
            try:
                targets = (
                    db.query(MonitoredTarget)
                    .filter(MonitoredTarget.status == "active")
                    .all()
                )
                for t in targets:
                    self._schedule_target(str(t.id), t.check_interval_hours)
                logger.info("[Scheduler] %d cibles actives chargées.", len(targets))
            finally:
                db.close()
        except Exception as exc:
            logger.error("[Scheduler] Chargement des cibles échoué : %s", exc)

    def _schedule_target(self, target_id: str, interval_hours: int) -> None:
        """Enregistre ou remplace le job APScheduler pour une cible."""
        if not self._scheduler:
            return
        job_id = f"monitor_{target_id}"
        self._scheduler.add_job(
            func=_run_check_sync,
            args=[target_id],
            trigger="interval",
            hours=interval_hours,
            id=job_id,
            replace_existing=True,
        )
        logger.debug("[Scheduler] Job enregistré : %s (toutes les %dh)", job_id, interval_hours)

    def add_target(self, target_id: str, interval_hours: int = 24) -> None:
        self._schedule_target(target_id, interval_hours)

    def remove_target(self, target_id: str) -> None:
        if not self._scheduler:
            return
        job_id = f"monitor_{target_id}"
        try:
            self._scheduler.remove_job(job_id)
            logger.debug("[Scheduler] Job supprimé : %s", job_id)
        except Exception:
            pass  # Job inexistant — ok

    def reschedule_report_job(self) -> None:
        """Replanifie le job de rapport (appelé après changement de config)."""
        self._schedule_report_job()

    def _schedule_report_job(self) -> None:
        """
        Enregistre le job de rapport périodique monitoring.
        Fréquence lue depuis NotificationConfig.report_frequency.
        Séparé des jobs monitor_{target_id} — n'appelle jamais check_target().
        """
        if not self._scheduler:
            return
        try:
            from backend.models.database import SessionLocal
            from backend.models.models import NotificationConfig

            db = SessionLocal()
            try:
                config = db.query(NotificationConfig).first()
                if not config or not config.report_enabled:
                    # Supprimer le job s'il existe mais le rapport est désactivé
                    try:
                        self._scheduler.remove_job("monitoring_report_job")
                        logger.info("[Scheduler] Job rapport désactivé et supprimé.")
                    except Exception:
                        pass
                    return

                freq = config.report_frequency or "weekly"
                hours = {"daily": 24, "weekly": 168, "monthly": 720}.get(freq, 168)

                self._scheduler.add_job(
                    func=_run_report_sync,
                    trigger="interval",
                    hours=hours,
                    id="monitoring_report_job",
                    replace_existing=True,
                )
                logger.info(
                    "[Scheduler] Job rapport enregistré : fréquence=%s (%dh)", freq, hours
                )
            finally:
                db.close()
        except Exception as exc:
            logger.error("[Scheduler] _schedule_report_job échoué : %s", exc)

    def shutdown(self) -> None:
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=False)


def _run_check_sync(target_id: str) -> None:
    """Wrapper synchrone pour APScheduler (appelle la coroutine async)."""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(check_target(target_id))
    except Exception as exc:
        logger.error("[Scheduler] _run_check_sync échoué pour %s : %s", target_id, exc)
    finally:
        try:
            loop.close()
        except Exception:
            pass


def _run_report_sync() -> None:
    """
    Wrapper synchrone APScheduler pour le job de rapport périodique.
    Distinct de _run_check_sync — job séparé, ne relance pas les scrapers.
    """
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_run_monitoring_report())
    except Exception as exc:
        logger.error("[ReportJob] _run_report_sync échoué : %s", exc)
    finally:
        try:
            loop.close()
        except Exception:
            pass


async def _run_monitoring_report() -> None:
    """
    Génère et envoie le rapport périodique de monitoring.
    Flux : Monitoring actuel → Investigations historiques → MonitoringAlert
           → Agrégation → Synthèse LLM → HTML → PDF → Slack (PDF + message)
    Ne lance aucun scraper. Lecture seule sur la DB.
    Met à jour last_report_date uniquement si l'envoi Slack réussit
    (ou si Slack est désactivé).
    """
    from backend.models.database import SessionLocal
    from backend.models.models import NotificationConfig

    db = SessionLocal()
    try:
        config = db.query(NotificationConfig).first()
        if not config or not config.report_enabled:
            logger.info("[ReportJob] Rapport désactivé — skip.")
            return

        from backend.services.report_generator import generate_monitoring_report_data
        from backend.services.report_generator import send_report_slack
        from backend.services.report_renderer import render_monitoring_html, html_to_pdf

        report_data = generate_monitoring_report_data(db, config)
        if not report_data:
            logger.warning("[ReportJob] Aucune donnée de rapport générée.")
            return

        # Générer le PDF
        try:
            html = render_monitoring_html(report_data)
            pdf  = html_to_pdf(html)
        except RuntimeError as exc:
            logger.error("[ReportJob] Génération PDF échouée : %s", exc)
            return

        # Envoi Slack avec le PDF si configuré
        slack_sent = False
        if config.report_slack_enabled:
            slack_sent = await send_report_slack(report_data, config, pdf)
        else:
            slack_sent = True  # Slack désactivé → considéré comme succès

        # Mettre à jour last_report_date uniquement si succès
        if slack_sent:
            config.last_report_date = datetime.utcnow()
            db.commit()
            logger.info("[ReportJob] Rapport généré et last_report_date mis à jour.")
        else:
            logger.warning(
                "[ReportJob] Envoi Slack échoué — last_report_date non mis à jour. "
                "Le prochain cycle reprendra cette période."
            )

    except Exception as exc:
        logger.error("[ReportJob] Erreur inattendue : %s", exc)
    finally:
        db.close()


async def check_target(target_id: str) -> None:
    """
    Exécute une vérification complète pour une cible surveillée.
    Isolé dans son propre try/except — n'affecte jamais les autres cibles.
    """
    from backend.models.database import SessionLocal
    from backend.models.models import MonitoredTarget, Investigation

    db = SessionLocal()
    try:
        target = db.query(MonitoredTarget).filter(
            MonitoredTarget.id == uuid.UUID(target_id)
        ).first()

        if not target or target.status != "active":
            logger.info("[Monitor] Cible %s inactive ou introuvable, skip.", target_id)
            return

        logger.info("[Monitor] Vérification de %s (%s)", target.target_value, target.target_type)

        # ── Pipeline identique aux investigations manuelles ──────────────────
        from backend.api.main import run_scrapers
        from backend.ai.ml_bridge import run_ml_llm_pipeline
        from backend.models.models import CollectedData
        from backend.services.ioc_extractor import extract_and_persist_ioc
        from backend.services.target_normalizer import normalize_target, upsert_target_history

        # Créer l'investigation
        inv = Investigation(
            target_type=target.target_type,
            target_value=target.target_value,
            target_normalized=target.target_normalized,
            status="running",
        )
        db.add(inv)
        db.commit()
        db.refresh(inv)

        try:
            scraper_results = await run_scrapers(target.target_type, target.target_value)
        except Exception as exc:
            logger.error("[Monitor] Scraping échoué pour %s : %s", target.target_value, exc)
            inv.status = "failed"
            db.commit()
            _update_next_check(db, target)
            return

        # Sauvegarder CollectedData
        for item in scraper_results:
            data = item["result"].get("data", {}) if item["result"].get("status") == "success" else {}
            db.add(CollectedData(
                investigation_id=inv.id,
                source=item["source"],
                data_type=item["data_type"],
                raw_data=item["result"],
                processed_data=data,
                risk_level=data.get("risk_level", "low"),
                ai_confidence=1.0,
            ))

        # Pipeline ML
        ai_analysis = None
        ml_risk_score = None
        try:
            ai_analysis = run_ml_llm_pipeline(
                target=target.target_value,
                target_type=target.target_type,
                scraper_results=scraper_results,
            )
            # Extraire le score selon le type de pipeline :
            # IP     → ip_ml.ip_ml_score  (float 0-1)
            # Domain → domain_ml.domain_ml_score (float 0-1)
            # URL    → url_ml.url_ml_score (float 0-1)
            # Tous   → risk_probability si disponible (float 0-1)
            # OSINT-only → osint_score (0-100 direct)
            raw_prob = ai_analysis.get("risk_probability")
            if raw_prob is not None:
                ml_risk_score = round(float(raw_prob) * 100, 2)
            else:
                # Chercher dans les sous-blocs par type
                ip_ml     = ai_analysis.get("ip_ml") or {}
                domain_ml = ai_analysis.get("domain_ml") or {}
                url_ml    = ai_analysis.get("url_ml") or {}
                ip_sc     = ip_ml.get("ip_ml_score")
                dom_sc    = domain_ml.get("domain_ml_score")
                url_sc    = url_ml.get("url_ml_score")
                sub_score = ip_sc or dom_sc or url_sc
                if sub_score is not None:
                    ml_risk_score = round(float(sub_score) * 100, 2)
                else:
                    # Types OSINT-only : osint_score est déjà en 0-100
                    osint_sc = ai_analysis.get("osint_score")
                    if osint_sc is not None:
                        ml_risk_score = float(osint_sc)

            # Si toujours None après tous les chemins → score indéterminé
            if ml_risk_score is None:
                logger.warning(
                    "[Monitor] Score ML indéterminé pour %s (pipeline=%s) — "
                    "investigation marquée completed avec score None",
                    target.target_value,
                    ai_analysis.get("pipeline_version", "unknown"),
                )
        except Exception as exc:
            logger.error("[Monitor] Pipeline ML échoué pour %s : %s", target.target_value, exc)
            inv.status = "failed"
            db.commit()
            _update_next_check(db, target)
            return

        # Finaliser l'investigation
        inv.status = "completed"
        inv.risk_score = ml_risk_score
        inv.ai_analysis = ai_analysis
        if ai_analysis and ai_analysis.get("risk_level"):
            inv.risk_level = ai_analysis["risk_level"]
        db.commit()

        # Extraction IOC (background-like, erreur non bloquante)
        try:
            extract_and_persist_ioc(db, str(inv.id), scraper_results)
            upsert_target_history(db, target.target_normalized, target.target_type)
        except Exception as exc:
            logger.warning("[Monitor] IOC/history échoué pour %s : %s", target.target_value, exc)

        # ── Comparaison avec le dernier score et génération des alertes ──────
        prev_score = target.last_score
        curr_score = ml_risk_score
        prev_level = _risk_level_from_score(prev_score) if prev_score is not None else None
        curr_level = inv.risk_level or _risk_level_from_score(curr_score)

        await _generate_monitoring_alerts(
            db=db,
            target=target,
            inv=inv,
            prev_score=prev_score,
            curr_score=curr_score,
            prev_level=prev_level,
            curr_level=curr_level,
            scraper_results=scraper_results,
        )

        # Mettre à jour la cible surveillée
        target.last_score = curr_score
        target.last_checked_at = datetime.utcnow()
        target.last_investigation_id = inv.id
        # Commit explicite AVANT _update_next_check pour ne pas perdre
        # last_score en cas d'échec de next_check_at
        try:
            db.commit()
        except Exception as exc:
            logger.error("[Monitor] Commit last_score échoué pour %s : %s",
                         target.target_value, exc)
            db.rollback()
        _update_next_check(db, target)

        logger.info(
            "[Monitor] %s terminé — score=%.1f level=%s",
            target.target_value, curr_score, curr_level,
        )

    except Exception as exc:
        logger.error("[Monitor] Erreur inattendue pour %s : %s", target_id, exc)
    finally:
        db.close()


def _update_next_check(db, target) -> None:
    """Met à jour next_check_at et commit."""
    target.next_check_at = datetime.utcnow() + timedelta(hours=target.check_interval_hours)
    try:
        db.commit()
    except Exception as exc:
        logger.error("[Monitor] _update_next_check commit échoué pour %s : %s",
                     getattr(target, "target_value", "?"), exc)
        db.rollback()


async def _generate_monitoring_alerts(
    db,
    target,
    inv,
    prev_score: Optional[float],
    curr_score: float,
    prev_level: Optional[str],
    curr_level: str,
    scraper_results: list,
) -> None:
    """
    Génère les MonitoringAlert selon les règles de seuil.
    Appelle notification_service.dispatch() pour chaque alerte créée.
    """
    from backend.models.models import MonitoringAlert
    from backend.services.alert_dedup import should_emit

    alerts_created = []

    # ── Règle 1 : variation du score ────────────────────────────────────────
    if prev_score is not None:
        diff = curr_score - prev_score
        if diff >= 30 and should_emit(db, str(target.id), "score_increase"):
            alert = MonitoringAlert(
                monitored_target_id=target.id,
                investigation_id=inv.id,
                severity="critical",
                event_type="score_increase",
                title=f"Score CRITICAL : +{diff:.1f} pts sur {target.target_value}",
                description=f"Score précédent : {prev_score:.1f} → Nouveau score : {curr_score:.1f}",
                previous_score=prev_score,
                current_score=curr_score,
                previous_level=prev_level,
                current_level=curr_level,
                notified_channels={"in_app": True, "email": False, "slack": False},
            )
            db.add(alert)
            alerts_created.append(alert)

        elif 15 <= diff < 30 and should_emit(db, str(target.id), "score_increase"):
            alert = MonitoringAlert(
                monitored_target_id=target.id,
                investigation_id=inv.id,
                severity="high",
                event_type="score_increase",
                title=f"Score HIGH : +{diff:.1f} pts sur {target.target_value}",
                description=f"Score précédent : {prev_score:.1f} → Nouveau score : {curr_score:.1f}",
                previous_score=prev_score,
                current_score=curr_score,
                previous_level=prev_level,
                current_level=curr_level,
                notified_channels={"in_app": True, "email": False, "slack": False},
            )
            db.add(alert)
            alerts_created.append(alert)

    # ── Règle 2 : transition de niveau ──────────────────────────────────────
    if (
        prev_level
        and prev_level != curr_level
        and should_emit(db, str(target.id), "level_transition")
    ):
        severity = curr_level.lower()
        alert = MonitoringAlert(
            monitored_target_id=target.id,
            investigation_id=inv.id,
            severity=severity,
            event_type="level_transition",
            title=f"Niveau {prev_level} → {curr_level} sur {target.target_value}",
            description=f"Transition de niveau détectée. Score : {curr_score:.1f}/100",
            previous_score=prev_score,
            current_score=curr_score,
            previous_level=prev_level,
            current_level=curr_level,
            notified_channels={"in_app": True, "email": False, "slack": False},
        )
        db.add(alert)
        alerts_created.append(alert)

    # ── Règle 3 : nouvel IOC malveillant ────────────────────────────────────
    new_ioc = _detect_new_malicious_ioc(target, scraper_results)
    if new_ioc and should_emit(db, str(target.id), "new_ioc"):
        alert = MonitoringAlert(
            monitored_target_id=target.id,
            investigation_id=inv.id,
            severity="high",
            event_type="new_ioc",
            title=f"Nouvel IOC malveillant détecté sur {target.target_value}",
            description=f"IOC apparu : {new_ioc}",
            previous_score=prev_score,
            current_score=curr_score,
            previous_level=prev_level,
            current_level=curr_level,
            notified_channels={"in_app": True, "email": False, "slack": False},
        )
        db.add(alert)
        alerts_created.append(alert)

    if alerts_created:
        db.commit()
        # Dispatch des notifications
        await _dispatch_notifications(db, target, inv, alerts_created)


def _detect_new_malicious_ioc(target, scraper_results: list) -> Optional[str]:
    """
    Détecte si un nouvel IOC malveillant est apparu depuis la dernière vérification.
    Compare les données scrapers actuels avec le contenu de la dernière investigation.
    Retourne le nom du nouvel IOC ou None.
    """
    # Extraire les IOC malveillants actuels
    current_iocs = set()
    for item in scraper_results:
        data = (item.get("result") or {}).get("data") or {}
        source = item.get("source", "")

        if source == "virustotal" and data.get("malicious", 0) > 0:
            current_iocs.add(f"vt:{item.get('source')}:malicious")
        if source == "urlhaus" and data.get("urlhaus_url_count", 0) > 0:
            current_iocs.add(f"urlhaus:{data.get('malware_family', 'unknown')}")
        if source == "alienvault_otx" and data.get("otx_pulse_count", 0) > 0:
            current_iocs.add(f"otx:{data.get('malware_family', 'unknown')}")

    if not current_iocs:
        return None

    # Si pas de vérification précédente, tout est "nouveau"
    if not target.last_investigation_id:
        return next(iter(current_iocs)) if current_iocs else None

    # Comparer avec la dernière investigation (simplification — check présence VT/URLhaus/OTX)
    # Dans une v2, on comparerait les IOC extraits stockés dans IocRelation
    return None  # Désactivé par défaut pour éviter les faux positifs sans historique complet


async def _dispatch_notifications(db, target, inv, alerts: list) -> None:
    """Dispatch les notifications pour chaque alerte créée."""
    try:
        from backend.models.models import NotificationConfig
        from backend.services.notification_service import dispatch

        config = db.query(NotificationConfig).first()
        if not config:
            return

        for alert in alerts:
            try:
                await dispatch(alert, config, inv)
            except Exception as exc:
                logger.warning("[Notify] Dispatch échoué pour alerte %s : %s", alert.id, exc)
    except Exception as exc:
        logger.error("[Notify] Erreur dispatch global : %s", exc)
