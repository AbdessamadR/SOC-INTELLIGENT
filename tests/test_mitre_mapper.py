
from intelligence.mitre_mapper import MitreMapper


mapper = MitreMapper()

test_attacks = [
    "DDoS",
    "DoS",
    "Brute Force",
    "Port Scanning",
    "Web Attacks",
    "Bots",
    "Unknown Attack"
]

for attack in test_attacks:
    result = mapper.map_attack(attack)

    print("\nATTAQUE :", attack)
    print("STATUT :", result["status"])
    print("TACTIQUES :", result["tactics"])
    print("TECHNIQUES :", [
        technique["id"] + " - " + technique["name"]
        for technique in result["techniques"]
    ])
    print("CONFIANCE :", result["confidence"])
