"""
generate_sample_data.py
Generates a realistic sample sales CSV for testing the dashboard.
Run: python generate_sample_data.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# Date range: 2 years of daily data
dates = pd.date_range("2022-01-01", "2023-12-31", freq="D")

# Products and regions
products = ["Laptop", "Phone", "Tablet", "Smartwatch", "Headphones"]
regions  = ["North", "South", "East", "West"]
categories = ["Electronics", "Accessories", "Wearables", "Audio"]
cat_map = {"Laptop":"Electronics","Phone":"Electronics",
           "Tablet":"Electronics","Smartwatch":"Wearables","Headphones":"Audio"}

records = []
for date in dates:
    n_orders = np.random.randint(5, 20)
    for _ in range(n_orders):
        product = np.random.choice(products, p=[0.3,0.3,0.2,0.1,0.1])
        region  = np.random.choice(regions)

        # Seasonal trend: Q4 peak, summer dip
        month = date.month
        seasonal = 1.0
        if month in [11, 12]: seasonal = 1.6
        elif month in [6, 7]:  seasonal = 0.8
        elif month in [1, 2]:  seasonal = 0.85
        day_of_week = date.dayofweek
        if day_of_week in [5, 6]: seasonal *= 1.15  # weekends

        base_price = {"Laptop":800,"Phone":500,"Tablet":350,"Smartwatch":200,"Headphones":150}[product]
        price = base_price * seasonal * np.random.uniform(0.9, 1.2)
        qty   = np.random.randint(1, 5)

        records.append({
            "Order_Date": date.strftime("%Y-%m-%d"),
            "Product":    product,
            "Category":   cat_map[product],
            "Region":     region,
            "Quantity":   qty,
            "Unit_Price": round(price, 2),
            "Revenue":    round(price * qty, 2),
            "Discount":   round(np.random.uniform(0, 0.2), 2),
            "Profit":     round(price * qty * np.random.uniform(0.1, 0.3), 2),
        })

df = pd.DataFrame(records)
out = Path("data/sample_sales.csv")
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"✅ Sample dataset saved: {out} ({len(df):,} rows)")
