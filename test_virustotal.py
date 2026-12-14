import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("VIRUSTOTAL_API_KEY")

ip = "8.8.8.8"

url = f"https://www.virustotal.com/api/v3/ip_addresses/{ip}"

headers = {
    "x-apikey": api_key
}

response = requests.get(url, headers=headers)

print("Status:", response.status_code)

if response.status_code == 200:
    data = response.json()

    stats = data["data"]["attributes"]["last_analysis_stats"]

    print("\nAnalyse VirusTotal")
    print("-" * 30)
    print("Malicious :", stats["malicious"])
    print("Suspicious:", stats["suspicious"])
    print("Harmless  :", stats["harmless"])
    print("Undetected:", stats["undetected"])
else:
    print(response.text)