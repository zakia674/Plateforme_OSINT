"""
Username OSINT Scraper
Uses: Sherlock (find social media accounts by username)
"""
import re
import subprocess
import json
from typing import Dict, Any, List
from backend.scrapers.base_scraper import BaseScraper

# Regex : username valide = alphanumérique + tirets/underscores/points, sans espace
_VALID_USERNAME_RE = re.compile(r'^[a-zA-Z0-9._\-]{1,64}$')


def _is_valid_username(username: str) -> bool:
    """
    Retourne True si le username est exploitable par Sherlock.
    Règles : pas d'espace, pas de caractères spéciaux hors . _ -
    """
    return bool(_VALID_USERNAME_RE.match(username.strip()))


class UsernameScraper(BaseScraper):
    """Scraper pour trouver tous les comptes d'un username"""

    def __init__(self):
        super().__init__({'rate_limit': 0.5})

    async def scrape(self, username: str) -> Dict[str, Any]:
        """
        Trouve tous les comptes sociaux d'un username.
        Retourne immédiatement si le username est invalide — sans lancer Sherlock.
        """
        # P0 : validation avant tout traitement
        if not _is_valid_username(username):
            return {
                'username': username,
                'input_valid': False,
                'input_error': (
                    f"Le nom d'utilisateur « {username} » contient des caractères invalides "
                    "(espaces ou caractères spéciaux non supportés). "
                    "Un username valide ne contient que des lettres, chiffres, tirets, underscores ou points."
                ),
                'sherlock_results': {'success': False, 'error': 'invalid_input'},
                'manual_checks': {},
            }

        return {
            'username': username,
            'input_valid': True,
            'sherlock_results': await self._run_sherlock(username),
            'manual_checks': self._check_popular_platforms(username),
        }

    async def _run_sherlock(self, username: str) -> Dict:
        """
        Lance Sherlock pour trouver le username sur 300+ sites.
        Distingue explicitement : succès avec résultats, succès sans résultats,
        échec Sherlock, Sherlock non installé, timeout.
        """
        try:
            result = subprocess.run(
                ['sherlock', username, '--json', '--timeout', '10', '--print-found'],
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode == 0:
                try:
                    output_lines = result.stdout.strip().split('\n')
                    json_line = None
                    for line in output_lines:
                        if line.startswith('{'):
                            json_line = line
                            break

                    if json_line:
                        data = json.loads(json_line)
                        return {
                            'found_count': len(data),
                            'accounts': data,
                            'success': True,
                            'scan_status': 'completed',
                        }

                except json.JSONDecodeError:
                    accounts_found = []
                    for line in result.stdout.split('\n'):
                        if '[+]' in line or '✓' in line:
                            accounts_found.append(line.strip())
                    return {
                        'found_count': len(accounts_found),
                        'accounts': accounts_found,
                        'success': True,
                        'scan_status': 'completed',
                    }

            # returncode != 0 → Sherlock a échoué
            return {
                'error': 'Sherlock exited with non-zero status',
                'stderr': result.stderr[:500] if result.stderr else '',
                'success': False,
                'scan_status': 'failed',
            }

        except FileNotFoundError:
            return {
                'error': 'Sherlock not installed',
                'success': False,
                'scan_status': 'not_installed',
            }
        except subprocess.TimeoutExpired:
            return {
                'error': 'Sherlock timeout (5 min exceeded)',
                'success': False,
                'scan_status': 'timeout',
            }
        except Exception as e:
            return {
                'error': str(e),
                'success': False,
                'scan_status': 'error',
            }

    def _check_popular_platforms(self, username: str) -> Dict:
        """
        Génère les URLs CANDIDATES pour les plateformes populaires.
        Ces URLs ne sont PAS vérifiées — templates uniquement.
        Ne jamais les compter comme comptes confirmés.
        """
        platforms = {
            'Twitter': f'https://twitter.com/{username}',
            'Instagram': f'https://instagram.com/{username}',
            'GitHub': f'https://github.com/{username}',
            'LinkedIn': f'https://linkedin.com/in/{username}',
            'Facebook': f'https://facebook.com/{username}',
            'Reddit': f'https://reddit.com/user/{username}',
            'YouTube': f'https://youtube.com/@{username}',
            'TikTok': f'https://tiktok.com/@{username}',
            'Twitch': f'https://twitch.tv/{username}',
            'Medium': f'https://medium.com/@{username}',
            'Pinterest': f'https://pinterest.com/{username}',
            'Snapchat': f'https://snapchat.com/add/{username}',
            'Telegram': f'https://t.me/{username}',
            'Spotify': f'https://open.spotify.com/user/{username}',
            'SoundCloud': f'https://soundcloud.com/{username}',
            'Steam': f'https://steamcommunity.com/id/{username}',
        }
        return {
            'count': len(platforms),
            'urls': platforms,
            'note': 'URLs potentielles — non vérifiées. Utilisez Sherlock pour confirmation.',
        }

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """
        Parse les résultats username.

        Distingue strictement :
          - input invalide → scan_status=invalid_input, risk_score=None
          - Sherlock non installé / timeout / erreur → scan_status=unavailable, risk_score=None
          - Scan réussi + 0 compte → scan_status=completed, risk_score=0
          - Scan réussi + N comptes → scan_status=completed, risk_score basé sur N

        Règle fondamentale : scan échoué ≠ 0 compte. Ne jamais retourner LOW
        lorsque les données sont indisponibles.
        """
        username  = raw_data.get('username')
        sherlock  = raw_data.get('sherlock_results', {})
        manual    = raw_data.get('manual_checks', {})

        # Cas 1 : username invalide — arrêt immédiat
        if not raw_data.get('input_valid', True):
            return {
                'username':          username,
                'scan_status':       'invalid_input',
                'input_error':       raw_data.get('input_error'),
                'accounts_found':    None,
                'verified_accounts': [],
                'potential_urls':    {},
                'sherlock_success':  False,
                'risk_score':        None,
                'risk_level':        None,
                'summary':           f"Username invalide : {raw_data.get('input_error', '')}",
            }

        scan_status = sherlock.get('scan_status', 'error')

        # Cas 2 : Sherlock indisponible ou échoué → données insuffisantes
        if not sherlock.get('success', False):
            reason = {
                'not_installed': 'Sherlock non installé',
                'timeout':       'Timeout Sherlock (> 5 min)',
                'failed':        'Sherlock a retourné une erreur',
                'invalid_input': 'Username invalide',
            }.get(scan_status, 'Sherlock indisponible')
            return {
                'username':          username,
                'scan_status':       'unavailable',
                'sherlock_error':    sherlock.get('error', reason),
                'sherlock_reason':   reason,
                'accounts_found':    None,   # None = inconnu, pas 0
                'verified_accounts': [],
                # Les potential_urls sont générées UNIQUEMENT si le username est valide
                # Étiquetées explicitement "non vérifiées"
                'potential_urls':    manual.get('urls', {}),
                'potential_urls_label': 'URLs potentielles — non vérifiées',
                'sherlock_success':  False,
                'risk_score':        None,   # Ne jamais retourner 0 sur échec
                'risk_level':        None,
                'summary':           f"Scan Sherlock indisponible ({reason}) — résultat non fiable",
            }

        # Cas 3 : Scan réussi — compiler uniquement les comptes confirmés par Sherlock
        verified_accounts = []
        if isinstance(sherlock.get('accounts'), dict):
            for platform, data in sherlock['accounts'].items():
                verified_accounts.append({
                    'platform': platform,
                    'url':      data if isinstance(data, str) else data.get('url_user'),
                    'verified': True,
                })
        elif isinstance(sherlock.get('accounts'), list):
            for line in sherlock['accounts']:
                verified_accounts.append({
                    'platform': line.split(':')[0].replace('[+]', '').strip(),
                    'info':     line,
                    'verified': True,
                })

        account_count = len(verified_accounts)

        # Score uniquement sur scan réussi
        # 0 compte confirmé = LOW (scan OK, rien trouvé) — valide et distinct de UNKNOWN
        risk_score = 0.0
        if account_count > 50:
            risk_score = 30
        elif account_count > 20:
            risk_score = 20
        elif account_count > 10:
            risk_score = 10

        return {
            'username':          username,
            'scan_status':       'completed',
            'accounts_found':    account_count,    # comptes CONFIRMÉS uniquement
            'verified_accounts': verified_accounts,
            # potential_urls = templates non vérifiés — jamais comptés dans accounts_found
            'potential_urls':    manual.get('urls', {}),
            'potential_urls_label': 'URLs potentielles — non vérifiées',
            'sherlock_success':  True,
            'risk_score':        risk_score,
            'risk_level':        self._get_risk_level(risk_score),
            'summary':           (
                f"{account_count} compte(s) confirmé(s) pour « {username} »"
                if account_count > 0 else
                f"Aucun compte confirmé pour « {username} » (scan complet)"
            ),
        }

    def _get_risk_level(self, score: float) -> str:
        if score >= 75: return 'critical'
        if score >= 50: return 'high'
        if score >= 25: return 'medium'
        return 'low'


# Test
if __name__ == "__main__":
    import asyncio

    async def test():
        print("=" * 70)
        print("🧪 TEST DU USERNAME SCRAPER")
        print("=" * 70)

        scraper = UsernameScraper()

        # Test avec un username populaire
        test_username = "google"  # Username connu sur plusieurs plateformes
        print(f"\n🔍 Searching for: {test_username}\n")
        print("⏳ Cela peut prendre 1-3 minutes...\n")

        result = await scraper.process(test_username)

        print("=" * 70)
        print("📊 RÉSULTATS")
        print("=" * 70)

        if result['status'] == 'success':
            data = result['data']

            print(f"\n👤 Username : {data['username']}")
            print(f"📊 Comptes trouvés : {data['accounts_found']}")

            if data['sherlock_success']:
                print(f"\n✅ COMPTES VÉRIFIÉS :")
                for i, account in enumerate(data['verified_accounts'][:15], 1):
                    platform = account.get('platform', 'Unknown')
                    url = account.get('url', account.get('info', ''))
                    print(f"   {i}. {platform}: {url}")

                if data['accounts_found'] > 15:
                    print(f"\n   ... et {data['accounts_found'] - 15} autres")

            print(f"\n📋 URLs potentielles générées : {len(data['potential_urls'])}")
            print(f"\n🎯 Score : {data['risk_score']:.1f}/100")
            print(f"📊 Niveau : {data['risk_level'].upper()}")
            print(f"\n📝 {data['summary']}")

        else:
            print(f"❌ Erreur : {result['error']}")

        print("\n" + "=" * 70)
        print("\n💡 Note : Sherlock vérifie 300+ sites, ça peut prendre du temps")
        print("💡 Si Sherlock n'est pas installé : pip install sherlock-project")

    asyncio.run(test())
