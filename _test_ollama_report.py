import asyncio, os, time, json, logging
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

async def run():
    from backend.models.database import SessionLocal
    from backend.models.models import NotificationConfig
    from backend.ai.llm_recommender import create_llm_provider

    db = SessionLocal()
    config = db.query(NotificationConfig).first()

    # 1. Vérifications statiques
    print("=== Vérifications statiques ===")
    import inspect
    from backend.services import report_generator
    src = inspect.getsource(report_generator._generate_llm_summary)
    print(f"  MockLLMProvider() dans _generate_llm_summary : {'OUI !!!' if 'MockLLMProvider()' in src else 'NON (correct)'}")
    print(f"  create_llm_provider() utilisé               : {'OUI' if 'create_llm_provider' in src else 'NON !!!'}")
    print(f"  LLM_PROVIDER dans .env                      : {os.environ.get('LLM_PROVIDER','absent')}")
    print(f"  OLLAMA_MODEL dans .env                      : {os.environ.get('OLLAMA_MODEL','absent')}")
    print(f"  OLLAMA_BASE_URL dans .env                   : {os.environ.get('OLLAMA_BASE_URL','absent')}")

    # 2. Provider instancié
    print("\n=== Provider instancié ===")
    provider = create_llm_provider()
    provider_name = type(provider).__name__
    provider_model = getattr(provider, '_model', '?')
    provider_url   = getattr(provider, '_base_url', '?')
    print(f"  Provider : {provider_name}")
    print(f"  Modèle   : {provider_model}")
    print(f"  Base URL : {provider_url}")
    if provider_name == "GroqLLMProvider":
        print("  !!! ERREUR : GroqLLMProvider utilisé au lieu d'Ollama !!!")
        db.close(); return
    if provider_name == "MockLLMProvider":
        print("  !!! ERREUR : MockLLMProvider utilisé !!!")
        db.close(); return

    # 3. Test direct Ollama JSON
    print("\n=== Test JSON Ollama direct ===")
    t0 = time.time()
    raw = provider.generate(
        system_prompt='Tu es un analyste. Réponds UNIQUEMENT en JSON valide avec un champ "summary". Format : {"summary": "..."}',
        user_prompt='2 cibles surveillées. HIGH=1, MEDIUM=1. Produis le JSON.'
    )
    elapsed = time.time() - t0
    print(f"  Réponse brute ({len(raw)} chars en {elapsed:.1f}s) : {raw[:150]}")
    try:
        parsed = json.loads(raw)
        json_ok = True
        extracted = parsed.get("summary", raw)
        print(f"  JSON valide : OUI  |  summary extrait : {extracted[:100]}")
    except json.JSONDecodeError:
        import re as _re
        match = _re.search(r'\{[^{}]*\}', raw, _re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                json_ok = True
                extracted = parsed.get("summary", raw)
                print(f"  JSON valide (extrait) : OUI  |  summary : {extracted[:100]}")
            except json.JSONDecodeError:
                json_ok = False
                extracted = raw
                print(f"  JSON invalide → fallback texte libre (géré) : {raw[:100]}")
        else:
            json_ok = False
            extracted = raw  # fallback texte libre
            print(f"  JSON invalide → fallback texte libre (géré) : {raw[:100]}")

    # 4. Workflow complet
    print("\n=== Workflow complet monitoring ===")
    from backend.services.report_generator import generate_monitoring_report_data
    t0 = time.time()
    rd = generate_monitoring_report_data(db, config)
    print(f"  report_data : {'OK' if rd else 'ECHEC'}  {time.time()-t0:.2f}s")
    if not rd:
        db.close(); return

    summary = rd.get("llm_summary", "")
    is_fallback = len(summary) < 80
    print(f"  Synthèse : {'OK' if not is_fallback else 'FALLBACK'} ({len(summary)} chars)")
    print(f"  Preview  : {summary[:180]}")

    from backend.services.report_renderer import render_monitoring_html, html_to_pdf
    html = render_monitoring_html(rd)
    pdf  = html_to_pdf(html)
    print(f"  HTML     : {len(html)} chars")
    print(f"  PDF      : {len(pdf)} bytes  sig={pdf[:4]}")

    from backend.services.report_generator import send_report_slack
    t0 = time.time()
    slack_ok = await send_report_slack(rd, config, pdf)
    print(f"  Slack    : {'OK' if slack_ok else 'ECHEC'}  {time.time()-t0:.2f}s")

    if slack_ok:
        before = config.last_report_date
        config.last_report_date = datetime.utcnow()
        db.commit()
        print(f"  last_report_date : mis à jour ({before} -> {config.last_report_date})")
    else:
        print(f"  last_report_date : non modifié (Slack échec)")

    # Résumé
    print("\n=== RÉSUMÉ ===")
    print(f"  Provider utilisé     : {provider_name}")
    print(f"  Modèle Ollama        : {provider_model}")
    print(f"  Synthèse générée     : {'OK' if not is_fallback else 'ECHEC (fallback)'}")
    print(f"  JSON valide          : {'OK' if json_ok else 'ECHEC (fallback texte)'}")
    print(f"  PDF                  : OK ({len(pdf)} bytes)")
    print(f"  Slack                : {'OK' if slack_ok else 'ECHEC'}")
    print(f"  last_report_date     : {'OK' if slack_ok else 'non modifié'}")

    db.close()

asyncio.run(run())
