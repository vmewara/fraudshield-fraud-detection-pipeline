import pandas as pd
import random
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "incoming_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []

for i in range(1000):
    rows.append({
        "transaction_id": f"TXN_{datetime.now().strftime('%Y%m%d%H%M%S')}_{i}",
        "amount": round(random.uniform(10, 50000), 2),
        "transaction_hour": random.randint(0, 23),
        "merchant_category": random.choice(
            ["Shopping", "Travel", "Food", "Fuel", "Electronics"]
        ),
        "foreign_transaction": random.randint(0, 1),
        "location_mismatch": random.randint(0, 1),
        "device_trust_score": round(random.uniform(0, 1), 2),
        "velocity_last_24h": random.randint(1, 20),
        "cardholder_age": random.randint(18, 80),
        "is_fraud": random.choices([0, 1], weights=[98, 2])[0]
    })

df = pd.DataFrame(rows)

filename = f"daily_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
output_path = OUTPUT_DIR / filename

df.to_csv(output_path, index=False)

print(f"Generated {len(df)} transactions")
print(f"Saved: {output_path}")
