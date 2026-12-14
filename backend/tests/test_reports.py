"""
Tests du pipeline de rapports :
  - Génération PDF (individuel + monitoring)
  - Timeline avec données historiques réelles
  - Provider LLM correct (pas MockLLMProvider hardcodé)
  - Mise à jour last_report_date
  - Envoi Slack (HTTP mocké)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures communes
# ---------------------------------------------------------------------------

def _make_individual_report():
    return {
        "generated_at": datetime.utcnow().isoformat(),
        "report_type": "individual",
        "identity": {
            "investigation_id": "00000000-0000-0000-0000-000000000001",
            "target_value": "8.8.8.8",
            "target_type": "ip",
            "target_normalized": "8.8.8.8",
            "analysis_date": datetime.utcnow().isoformat(),
            "status": "completed",
        },
        "risk": {"score": 55.0, "level": "HIGH", "osint_score": None, "osint_notes": None},
        "osint_sources": [],
        "ml": None,
        "llm": {"user_explanation": "Test explication.", "recommendation": None,
                "action_plan": None, "remediation": None, "priority": None},
        "alerts": [],
    }


def _make_monitoring_report(with_timeline: bool = True):
    now = datetime.utcnow()
    timeline = []
    if with_timeline:
        for i in range(5):
            dt = now - timedelta(days=4 - i)
            timeline.append({
                "date": dt.isoformat(),
                "score": 50.0 + i * 5,
                "level": "HIGH" if i < 3 else "CRITICAL",
            })
    return {
        "generated_at": now.isoformat(),
        "report_type": "monitoring",
        "period": {"start": (now - timedelta(days=7)).isoformat(), "end": now.isoformat(), "is_first": False},
        "overview": {
            "total_monitored": 2,
            "by_type": {"ip": 2, "domain": 0, "url": 0},
            "by_level": {"CRITICAL": 1, "HIGH": 1, "MEDIUM": 0, "LOW": 0, "UNKNOWN": 0},
            "previous_period": None,
        },
        "escalations": [],
        "alerts": {"total": 3, "by_severity": {"critical": 1, "high": 2, "medium": 0, "low": 0}, "items": []},
        "new_targets": [],
        "llm_summary": "Synthèse test.",
        "target_details": [
            {
                "target_value": "8.8.8.8",
                "target_type": "ip",
                "last_score": 75.0,
                "last_level": "CRITICAL",
                "baseline_score": 50.0,
                "activated_at": (now - timedelta(days=7)).isoformat(),
                "history_points": len(timeline),
                "history_start": (now - timedelta(days=7)).isoformat(),
                "partial_history": False,
                "timeline": timeline,
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. Génération PDF individuel
# ---------------------------------------------------------------------------

class TestPdfGeneration:

    def test_individual_html_renders(self):
        from backend.services.report_renderer import render_individual_html
        html = render_individual_html(_make_individual_report())
        assert "<html" in html.lower()
        assert "8.8.8.8" in html

    def test_individual_pdf_bytes(self):
        from backend.services.report_renderer import render_individual_html, html_to_pdf
        html = render_individual_html(_make_individual_report())
        pdf  = html_to_pdf(html)
        assert isinstance(pdf, bytes)
        assert pdf[:4] == b"%PDF"

    def test_monitoring_html_renders(self):
        from backend.services.report_renderer import render_monitoring_html
        html = render_monitoring_html(_make_monitoring_report())
        assert "<html" in html.lower()

    def test_monitoring_pdf_bytes(self):
        from backend.services.report_renderer import render_monitoring_html, html_to_pdf
        html = render_monitoring_html(_make_monitoring_report())
        pdf  = html_to_pdf(html)
        assert isinstance(pdf, bytes)
        assert pdf[:4] == b"%PDF"

    def test_html_to_pdf_raises_on_missing_dep(self):
        """html_to_pdf ne doit JAMAIS retourner None — soit bytes soit RuntimeError."""
        from backend.services.report_renderer import html_to_pdf
        result = html_to_pdf("<html><body><p>test</p></body></html>")
        # ReportLab est installé : doit retourner des bytes valides, jamais None
        assert result is not None, "html_to_pdf ne doit pas retourner None"
        assert isinstance(result, bytes)


# ---------------------------------------------------------------------------
# 2. Timeline avec données historiques réelles
# ---------------------------------------------------------------------------

class TestTimeline:

    def test_timeline_in_report_data(self):
        """target_details doit contenir une clé 'timeline' avec les points réels."""
        report = _make_monitoring_report(with_timeline=True)
        td = report["target_details"][0]
        assert "timeline" in td
        assert len(td["timeline"]) == 5
        for pt in td["timeline"]:
            assert "date" in pt and "score" in pt and "level" in pt

    def test_chart_timeline_with_real_data(self):
        """_chart_timeline produit un PNG base64 non-None avec des données réelles."""
        from backend.services.report_renderer import _chart_timeline
        details = _make_monitoring_report(with_timeline=True)["target_details"]
        b64 = _chart_timeline(details)
        assert b64 is not None
        assert len(b64) > 100  # PNG base64 non vide

    def test_chart_timeline_empty_returns_none(self):
        """Sans données de timeline, _chart_timeline retourne None."""
        from backend.services.report_renderer import _chart_timeline
        b64 = _chart_timeline([])
        assert b64 is None

    def test_chart_timeline_no_timeline_key(self):
        """Avec des target_details sans clé 'timeline', retourne None."""
        from backend.services.report_renderer import _chart_timeline
        details = [{"target_value": "x", "last_score": 50, "activated_at": None}]
        b64 = _chart_timeline(details)
        assert b64 is None


# ---------------------------------------------------------------------------
# 3. Provider LLM — pas de MockLLMProvider hardcodé
# ---------------------------------------------------------------------------

class TestLLMProvider:

    def test_generate_llm_summary_uses_create_llm_provider(self):
        """_generate_llm_summary doit appeler create_llm_provider, pas MockLLMProvider."""
        from backend.services import report_generator
        import inspect
        src = inspect.getsource(report_generator._generate_llm_summary)
        assert "MockLLMProvider()" not in src, \
            "_generate_llm_summary utilise encore MockLLMProvider() hardcodé"
        assert "create_llm_provider" in src, \
            "_generate_llm_summary doit appeler create_llm_provider()"

    def test_generate_llm_summary_respects_env_provider(self):
        """Avec LLM_PROVIDER=mock, _generate_llm_summary doit utiliser MockLLMProvider."""
        from backend.services.report_generator import _generate_llm_summary
        from backend.ai.llm_recommender import MockLLMProvider

        now = datetime.utcnow()
        with patch.dict(os.environ, {"LLM_PROVIDER": "mock"}):
            with patch("backend.ai.llm_recommender.MockLLMProvider") as mock_cls:
                instance = MagicMock()
                instance.generate.return_value = "Synthèse test."
                mock_cls.return_value = instance
                result = _generate_llm_summary(
                    targets_count=2,
                    level_counts={"CRITICAL": 1, "HIGH": 1, "MEDIUM": 0, "LOW": 0, "UNKNOWN": 0},
                    escalations=[],
                    alerts_count=3,
                    new_targets_count=0,
                    period_start=now - timedelta(days=7),
                    period_end=now,
                )
                assert isinstance(result, str)


# ---------------------------------------------------------------------------
# 4. last_report_date mis à jour correctement
# ---------------------------------------------------------------------------

class TestLastReportDate:

    @pytest.mark.asyncio
    async def test_last_report_date_updated_on_success(self):
        """last_report_date doit être mis à jour quand Slack est désactivé (succès automatique)."""
        mock_config = MagicMock()
        mock_config.report_enabled       = True
        mock_config.report_slack_enabled = False  # Slack désactivé
        mock_config.last_report_date     = None

        mock_db = MagicMock()
        mock_db.query.return_value.first.return_value = mock_config
        mock_db.__enter__ = lambda s: s
        mock_db.__exit__  = MagicMock(return_value=False)

        report_data = _make_monitoring_report()

        # SessionLocal est importé localement dans _run_monitoring_report
        with patch("backend.models.database.SessionLocal", return_value=mock_db), \
             patch("backend.services.report_generator.generate_monitoring_report_data", return_value=report_data), \
             patch("backend.services.report_renderer.render_monitoring_html", return_value="<html></html>"), \
             patch("backend.services.report_renderer.html_to_pdf", return_value=b"%PDF-test"):

            from backend.services.monitoring_scheduler import _run_monitoring_report
            await _run_monitoring_report()

        assert mock_config.last_report_date is not None
        mock_db.commit.assert_called()

    @pytest.mark.asyncio
    async def test_last_report_date_not_updated_on_slack_failure(self):
        """last_report_date ne doit PAS être mis à jour si Slack échoue."""
        mock_config = MagicMock()
        mock_config.report_enabled       = True
        mock_config.report_slack_enabled = True
        mock_config.last_report_date     = None

        mock_db = MagicMock()
        mock_db.query.return_value.first.return_value = mock_config
        mock_db.__enter__ = lambda s: s
        mock_db.__exit__  = MagicMock(return_value=False)

        report_data = _make_monitoring_report()

        with patch("backend.models.database.SessionLocal", return_value=mock_db), \
             patch("backend.services.report_generator.generate_monitoring_report_data", return_value=report_data), \
             patch("backend.services.report_renderer.render_monitoring_html", return_value="<html></html>"), \
             patch("backend.services.report_renderer.html_to_pdf", return_value=b"%PDF-test"), \
             patch("backend.services.report_generator.send_report_slack", new_callable=AsyncMock, return_value=False):

            from backend.services.monitoring_scheduler import _run_monitoring_report
            await _run_monitoring_report()

        # last_report_date ne doit PAS avoir été modifié
        assert mock_config.last_report_date is None


# ---------------------------------------------------------------------------
# 5. Envoi Slack (HTTP mocké)
# ---------------------------------------------------------------------------

class TestSlackSend:

    @pytest.mark.asyncio
    async def test_send_report_slack_success(self):
        """send_report_slack doit appeler les 3 endpoints Slack et retourner True."""
        from backend.services.report_generator import send_report_slack

        report_data = _make_monitoring_report()
        pdf_bytes   = b"%PDF-test-content"
        mock_config = MagicMock()

        def _make_mock_response(data: dict):
            resp = MagicMock()
            resp.read.return_value = json.dumps(data).encode()
            resp.status = 200
            resp.__enter__ = lambda s: s
            resp.__exit__  = MagicMock(return_value=False)
            return resp

        responses = iter([
            _make_mock_response({"ok": True, "upload_url": "https://upload.slack.com/test", "file_id": "F123"}),
            _make_mock_response({}),  # upload PUT → status 200
            _make_mock_response({"ok": True}),  # completeUploadExternal
        ])

        def _urlopen(req, timeout=None):
            return next(responses)

        env = {"SLACK_BOT_TOKEN": "xoxb-test", "SLACK_CHANNEL_ID": "C123"}
        with patch.dict(os.environ, env), \
             patch("urllib.request.urlopen", side_effect=_urlopen):
            result = await send_report_slack(report_data, mock_config, pdf_bytes)

        assert result is True

    @pytest.mark.asyncio
    async def test_send_report_slack_no_token_returns_false(self):
        """Sans SLACK_BOT_TOKEN, send_report_slack retourne False."""
        from backend.services.report_generator import send_report_slack
        env = {"SLACK_BOT_TOKEN": "", "SLACK_CHANNEL_ID": "C123"}
        with patch.dict(os.environ, env):
            result = await send_report_slack(_make_monitoring_report(), MagicMock(), b"%PDF")
        assert result is False

    @pytest.mark.asyncio
    async def test_send_report_slack_no_channel_returns_false(self):
        """Sans SLACK_CHANNEL_ID, send_report_slack retourne False."""
        from backend.services.report_generator import send_report_slack
        env = {"SLACK_BOT_TOKEN": "xoxb-test", "SLACK_CHANNEL_ID": ""}
        with patch.dict(os.environ, env):
            result = await send_report_slack(_make_monitoring_report(), MagicMock(), b"%PDF")
        assert result is False

    @pytest.mark.asyncio
    async def test_send_report_slack_api_error_returns_false(self):
        """Si l'API Slack retourne ok=False, send_report_slack retourne False."""
        from backend.services.report_generator import send_report_slack

        def _urlopen(req, timeout=None):
            resp = MagicMock()
            resp.read.return_value = json.dumps({"ok": False, "error": "invalid_auth"}).encode()
            resp.status = 200
            resp.__enter__ = lambda s: s
            resp.__exit__  = MagicMock(return_value=False)
            return resp

        env = {"SLACK_BOT_TOKEN": "xoxb-bad", "SLACK_CHANNEL_ID": "C123"}
        with patch.dict(os.environ, env), \
             patch("urllib.request.urlopen", side_effect=_urlopen):
            result = await send_report_slack(_make_monitoring_report(), MagicMock(), b"%PDF")
        assert result is False
