"""
utils/forecasting.py
Prophet and ARIMA forecasting engines.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ── PROPHET ───────────────────────────────────────────────────
def run_prophet(
    df: pd.DataFrame,
    date_col: str,
    sales_col: str,
    horizon: int,
    freq: str = "D"
) -> tuple[pd.DataFrame | None, object | None, str | None]:
    """
    Train Facebook Prophet and return forecast DataFrame.
    Returns: (forecast_df, prophet_model, error_string)
    """
    try:
        from prophet import Prophet
    except ImportError:
        try:
            from fbprophet import Prophet
        except ImportError:
            return None, None, "Prophet not installed. Run: pip install prophet"

    try:
        # Prophet requires columns ds (date) and y (target)
        df_prophet = df[[date_col, sales_col]].rename(
            columns={date_col: "ds", sales_col: "y"}
        )
        df_prophet["ds"] = pd.to_datetime(df_prophet["ds"])
        df_prophet["y"]  = pd.to_numeric(df_prophet["y"], errors="coerce").fillna(0)

        # Determine seasonality based on data length
        n_days = (df_prophet["ds"].max() - df_prophet["ds"].min()).days
        yearly  = n_days >= 365
        weekly  = n_days >= 14

        model = Prophet(
            yearly_seasonality  = yearly,
            weekly_seasonality  = weekly,
            daily_seasonality   = False,
            seasonality_mode    = "multiplicative" if df_prophet["y"].std() / (df_prophet["y"].mean() + 1e-9) > 0.3 else "additive",
            changepoint_prior_scale = 0.1,
        )
        model.fit(df_prophet)

        future = model.make_future_dataframe(periods=horizon, freq=freq)
        forecast = model.predict(future)

        # Build clean output
        out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]].copy()
        out.columns = [date_col, "forecast", "lower_bound", "upper_bound", "trend"]
        out["forecast"]    = out["forecast"].clip(lower=0).round(2)
        out["lower_bound"] = out["lower_bound"].clip(lower=0).round(2)
        out["upper_bound"] = out["upper_bound"].clip(lower=0).round(2)
        out["trend"]       = out["trend"].round(2)

        return out, model, None

    except Exception as e:
        return None, None, str(e)


# ── ARIMA ─────────────────────────────────────────────────────
def run_arima(
    df: pd.DataFrame,
    date_col: str,
    sales_col: str,
    horizon: int,
    freq: str = "D"
) -> tuple[pd.DataFrame | None, object | None, str | None]:
    """
    Train auto-ARIMA and return forecast DataFrame.
    Returns: (forecast_df, model_obj, error_string)
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        return None, None, "statsmodels not installed. Run: pip install statsmodels"

    try:
        series = df.set_index(date_col)[sales_col].asfreq(freq, fill_value=0)
        series = series.fillna(0).clip(lower=0)

        # Simple differencing check for stationarity
        adf_stat = adfuller(series.dropna())[1]
        d = 0 if adf_stat < 0.05 else 1

        # Fit SARIMAX with safe defaults
        model = SARIMAX(
            series,
            order=(1, d, 1),
            seasonal_order=(1, 1, 0, _get_seasonal_period(freq)),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=200)

        forecast_obj = fit.get_forecast(steps=horizon)
        fc_mean = forecast_obj.predicted_mean
        fc_ci   = forecast_obj.conf_int(alpha=0.2)

        # Build last historical date and future index
        last_date = series.index[-1]
        future_idx = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]

        out = pd.DataFrame({
            date_col:      future_idx,
            "forecast":    fc_mean.values[:horizon].clip(0).round(2),
            "lower_bound": fc_ci.iloc[:horizon, 0].clip(0).round(2),
            "upper_bound": fc_ci.iloc[:horizon, 1].clip(0).round(2),
        })

        # Prepend historical fitted values for plotting
        fitted = fit.fittedvalues.reset_index()
        fitted.columns = [date_col, "forecast"]
        fitted["lower_bound"] = fitted["forecast"] * 0.9
        fitted["upper_bound"] = fitted["forecast"] * 1.1
        fitted["trend"]       = fitted["forecast"]
        out["trend"] = out["forecast"]

        combined = pd.concat([fitted, out], ignore_index=True)

        return combined, fit, None

    except Exception as e:
        return None, None, str(e)


def _get_seasonal_period(freq: str) -> int:
    """Map pandas frequency string to seasonal period."""
    mapping = {
        "D": 7,   # weekly seasonality in daily data
        "W": 52,  # yearly in weekly
        "MS": 12, # monthly
        "M": 12,
        "QS": 4,
        "Q": 4,
    }
    return mapping.get(freq, 7)
