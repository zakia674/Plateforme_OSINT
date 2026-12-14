import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

const http = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,
});

http.interceptors.request.use((config) => {
  const token = localStorage.getItem('osint_token');
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

http.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error.response?.status;
    const message = error.response?.data?.detail ?? error.message;
    return Promise.reject({ status, message });
  }
);

export const loginApi = (email, password) =>
  http.post('/auth/login', { email, password }, { timeout: 10000 }).then((r) => r.data);

export const submitDemoRequest = (payload) =>
  http.post('/demo', payload).then((r) => r.data);

export const getDemoRequests = () =>
  http.get('/admin/demo-requests').then((r) => r.data);

export const updateDemoRequestStatus = (id, status) =>
  http.patch(`/admin/demo-requests/${id}`, { status }).then((r) => r.data);

export const checkActivationToken = (token) =>
  http.get('/auth/activate', { params: { token } }).then((r) => r.data);

export const activateAccount = (token, password, password_confirm) =>
  http.post('/auth/activate', { token, password, password_confirm }).then((r) => r.data);

export const getInvestigations = () =>
  http.get('/investigations').then((r) => r.data);

export const getAlerts = () =>
  http.get('/alerts').then((r) => r.data);

export const getInvestigation = (id) =>
  http.get(`/investigations/${id}`).then((r) => r.data);

export const createInvestigation = (payload) =>
  http.post('/investigations', payload, { timeout: 300000 }).then((r) => r.data);

export const getReportsList = () =>
  http.get('/reports').then((r) => r.data);

export const getReportConfig = () =>
  http.get('/reports/monitoring/config').then((r) => r.data);

export const updateReportConfig = (payload) =>
  http.put('/reports/monitoring/config', payload).then((r) => r.data);

export const getMonitoringReportPreview = () =>
  http.get('/reports/monitoring/preview').then((r) => r.data);

export const exportIndividualReport = (investigationId) =>
  http.get(`/reports/${investigationId}/export`, { responseType: 'blob', timeout: 300000 }).then((r) => r.data);

export const exportMonitoringReport = () =>
  http.get('/reports/monitoring/export', { responseType: 'blob', timeout: 300000 }).then((r) => r.data);

// ── Plan d'action persistant ──────────────────────────────────────────────────
export const getActionPlan = (invId) =>
  http.get(`/investigations/${invId}/action-plan`).then((r) => r.data);

export const updateActionItem = (invId, itemIndex, status) =>
  http.patch(`/investigations/${invId}/action-plan/${itemIndex}`, { status }).then((r) => r.data);

// ── Threat Intelligence ───────────────────────────────────────────────────
export const getThreatIntelGeo         = () =>
  http.get('/threat-intel/geo').then((r) => r.data);
export const getThreatIntelIoc         = (value) =>
  http.get(`/threat-intel/ioc/${encodeURIComponent(value)}`).then((r) => r.data);
export const getThreatIntelCorrelation = () =>
  http.get('/threat-intel/correlation').then((r) => r.data);
export const getThreatIntelFeed        = (params) =>
  http.get('/threat-intel/feed', { params }).then((r) => r.data);
export const getThreatIntelStats       = () =>
  http.get('/threat-intel/stats').then((r) => r.data);
export const getThreatIntelTimeline    = (days = 30) =>
  http.get('/threat-intel/timeline', { params: { days } }).then((r) => r.data);
