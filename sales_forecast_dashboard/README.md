# 📊 Sales Forecasting Dashboard
### Mini Project — Data Science & Analytics

An interactive Streamlit dashboard that uploads **any sales dataset**, auto-detects columns,
cleans the data, trains a **Prophet or ARIMA** time-series model, and visualizes historical
trends, forecasts, and seasonal patterns.

---

## 🗂️ Folder Structure

```
sales_forecast_dashboard/
│
├── app.py                    ← Main Streamlit application
├── requirements.txt          ← Python dependencies
├── generate_sample_data.py   ← Script to create a test dataset
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py        ← File reading, column detection, data cleaning
│   ├── forecasting.py        ← Prophet & ARIMA forecasting engines
│   └── viz.py                ← All Plotly chart builders
│
└── data/
    └── sample_sales.csv      ← Generated test data (after running generator)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Forecasting — Primary | Facebook Prophet |
| Forecasting — Alternative | ARIMA (statsmodels SARIMAX) |
| Visualization | Plotly |
| File Support | openpyxl, xlrd |

---

## ⚙️ Setup & Run Locally

### Step 1 — Clone / Download the project

```bash
# Place all files in a folder named: sales_forecast_dashboard
cd sales_forecast_dashboard
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate (Linux / macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Prophet installation may take a minute. It requires `pystan`.
> If you get an error: `pip install pystan==2.19.1.1 prophet`

### Step 4 — Generate sample data (optional)

```bash
python generate_sample_data.py
```
This creates `data/sample_sales.csv` — a 2-year daily electronics sales dataset.

### Step 5 — Run the dashboard

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 📋 How to Use

1. **Upload** any CSV or Excel file using the sidebar uploader
2. The system **auto-detects** date, sales, and category columns
3. Review the **column detection results** — override in sidebar if needed
4. **Data cleaning** runs automatically (missing values, outliers, resampling)
5. Set your **Forecast Horizon** (7–365 days) and **Model** in the sidebar
6. Click **🚀 Run Forecast**
7. Explore tabs: Trend · By Category · Seasonality · Forecast · Components

---

## 🧾 Accepted Dataset Formats

Your CSV/Excel file should have at minimum:
- A **date column** (e.g. `date`, `order_date`, `timestamp`)
- A **sales column** (e.g. `sales`, `revenue`, `amount`, `quantity`)

Optional but supported:
- Category / product / region columns for segmented views

**Example headers that auto-detect correctly:**
```
Order_Date, Product, Category, Region, Revenue, Quantity, Profit
```

---

## ⚠️ Error Handling

| Scenario | What Happens |
|---|---|
| No date column found | Warning shown, user prompted to enter column name manually |
| No sales column found | Dropdown appears to manually select from numeric columns |
| Wrong file format | Clear error message with guidance |
| Missing values | Auto-interpolated with linear method |
| Negative sales | Rows removed automatically |
| Outliers | Capped at 1st–99th percentile using IQR |

---

## 📈 UI Layout

```
┌─────────────────────────────────────────────────────────┐
│  SIDEBAR                  │  MAIN AREA                  │
│  • Upload file            │                             │
│  • Model choice           │  📊 Dataset Overview Cards  │
│  • Forecast horizon       │  🏷️ Column tags              │
│  • Frequency              │  ✅ Detected column alerts   │
│  • Column overrides       │  🧹 Cleaning log             │
│  • 🚀 Run Forecast btn    │                             │
│                           │  Tabs: Trend | Category |   │
│                           │        Correlation          │
│                           │                             │
│                           │  KPI cards (after forecast) │
│                           │  Tabs: Forecast | Seasonal  │
│                           │        Data Table           │
│                           │  ⬇️ Download forecast CSV   │
└─────────────────────────────────────────────────────────┘
```

---

## 👨‍💻 Author Notes

- **Prophet** is recommended for most sales datasets — it handles seasonality, holidays, and trend changes automatically.
- **ARIMA** is a classic statistical model and works well for stationary or short-horizon data.
- For large files (>100K rows), aggregation to weekly/monthly frequency is recommended for faster training.
