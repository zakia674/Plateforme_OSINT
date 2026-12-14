from backend.models.database import SessionLocal
from backend.models.models import Investigation, CollectedData, Alert, IocRelation, ActionPlanItem
from backend.services.report_generator import build_individual_report
from backend.services.report_renderer import render_individual_html, html_to_pdf
import traceback

db = SessionLocal()
inv = db.query(Investigation).filter(
    Investigation.status=='completed', Investigation.target_type=='ip'
).order_by(Investigation.risk_score.desc()).first()
print(f'Testing: {inv.target_value} | score={inv.risk_score} | level={inv.risk_level}')

cd  = db.query(CollectedData).filter(CollectedData.investigation_id==inv.id).all()
al  = db.query(Alert).filter(Alert.investigation_id==inv.id).all()
ioc = db.query(IocRelation).filter(IocRelation.investigation_id==inv.id).limit(80).all()
ap  = db.query(ActionPlanItem).filter(ActionPlanItem.investigation_id==inv.id).all()

try:
    rd   = build_individual_report(inv, cd, al, ioc_relations=ioc, action_items=ap)
    html = render_individual_html(rd)
    pdf  = html_to_pdf(html)
    print(f'PDF: {len(pdf)} bytes')
    with open('rapport_test.pdf', 'wb') as f:
        f.write(pdf)
    print('Saved: rapport_test.pdf')

    # Verifier absence de symboles problematiques
    checks = [
        ('No checkmark symbol', 'checkmark' not in html and '&#10004;' not in html),
        ('No warning symbol',   '&#9888;' not in html),
        ('Matrix in HTML',      '0d1b4b' in html),
        ('PDF has content',     len(pdf) > 3000),
        ('No special bullets',  ('✓ ' not in html or ('Point' in html and '✓ ' not in html.split('Point')[0]))),
    ]
    for name, ok in checks:
        print(f'  {"[OK]" if ok else "[FAIL]"} {name}')
except Exception as e:
    traceback.print_exc()
finally:
    db.close()
