"""Synthetic delivery data for trying an analysis without a private file."""
import numpy as np
import pandas as pd


def delivery_sample():
    rng = np.random.default_rng(42)
    rows = 240
    data = {
        column: rng.integers(1, 50, rows)
        for column in ("vendor_defect_rate", "stock_on_hand", "purchase_cost",
                       "units_sold", "discount_pct")
    }
    for column in ("is_preferred_supplier", "is_holiday"):
        data[column] = rng.integers(0, 2, rows)
    for column in ("category", "subcategory", "supplier_id", "channel",
                   "dc_id", "store_id", "country", "city"):
        data[column] = rng.choice(["A", "B", "C", "D"], rows)
    data["lead_time_days"] = 3 + data["vendor_defect_rate"] * .2 + rng.uniform(0, 5, rows)
    data["date"] = pd.date_range("2025-01-01", periods=rows)
    return pd.DataFrame(data)
