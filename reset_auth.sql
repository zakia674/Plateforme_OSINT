-- Reset complet des tables d'authentification
-- Conserve toutes les investigations, alertes et données OSINT

DELETE FROM action_plan_items;
DELETE FROM invitation_tokens;
DELETE FROM notification_configs;
DELETE FROM monitoring_alerts;
DELETE FROM monitored_targets;
DELETE FROM users;
DELETE FROM organizations;
