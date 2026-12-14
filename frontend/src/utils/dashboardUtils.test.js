import { describe, it, expect } from 'vitest';
import fc from 'fast-check';
import { computeDashboardStats, getTopRecent } from './dashboardUtils';

// Arbitraire pour un statut valide
const statusArb = fc.constantFrom('pending', 'running', 'completed', 'failed');

// Arbitraire pour une investigation minimale
const investigationArb = fc.record({
  id: fc.uuid(),
  status: statusArb,
  created_at: fc.date({ min: new Date('2020-01-01'), max: new Date('2026-12-31') })
    .map((d) => d.toISOString()),
});

// Arbitraire pour une alerte minimale
const alertArb = fc.record({
  id: fc.uuid(),
  created_at: fc.date({ min: new Date('2020-01-01'), max: new Date('2026-12-31') })
    .map((d) => d.toISOString()),
});

describe('computeDashboardStats — Propriété 1', () => {
  it('somme des statuts === total, alertsCount === alerts.length', () => {
    fc.assert(
      fc.property(fc.array(investigationArb), fc.array(alertArb), (investigations, alerts) => {
        const stats = computeDashboardStats(investigations, alerts);
        expect(stats.total).toBe(investigations.length);
        expect(stats.pending + stats.running + stats.completed + stats.failed).toBe(stats.total);
        expect(stats.alertsCount).toBe(alerts.length);
      }),
      { numRuns: 100 }
    );
  });
});

describe('getTopRecent — Propriété 2', () => {
  it('au plus N éléments, triés par date décroissante, tous dans la liste originale', () => {
    fc.assert(
      fc.property(fc.array(alertArb), fc.integer({ min: 1, max: 20 }), (items, n) => {
        const result = getTopRecent(items, n);
        expect(result.length).toBeLessThanOrEqual(n);
        for (let i = 0; i < result.length - 1; i++) {
          expect(new Date(result[i].created_at).getTime()).toBeGreaterThanOrEqual(
            new Date(result[i + 1].created_at).getTime()
          );
        }
        result.forEach((item) => expect(items).toContain(item));
      }),
      { numRuns: 100 }
    );
  });
});
