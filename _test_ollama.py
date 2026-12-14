import urllib.request, json, time

data = json.dumps({
    'model': 'llama3.2:1b',
    'messages': [{'role': 'user', 'content': 'reply OK only'}],
    'stream': False
}).encode()

req = urllib.request.Request(
    'http://localhost:11434/api/chat',
    data=data,
    headers={'Content-Type': 'application/json'}
)

t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.loads(r.read())
        elapsed = time.time() - t0
        print(f'OK en {elapsed:.1f}s')
        print('Réponse:', body['message']['content'][:80])
except Exception as e:
    print(f'Echec en {time.time()-t0:.1f}s: {e}')
