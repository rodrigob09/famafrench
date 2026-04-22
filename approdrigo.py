
import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt


st.set_page_config(page_title="Factor-Based Portfolio & Alpha Analyzer", layout="wide")


FF3_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"


@st.cache_data(show_spinner=False)
def fetch_price_data(tickers, start, end):
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=False,
    )

    if data.empty:
        raise ValueError("No price data returned. Check the tickers or date range.")

    if len(tickers) == 1:
        close = data["Close"].to_frame(name=tickers[0])
    else:
        close = pd.DataFrame({t: data[t]["Close"] for t in tickers if ("Close" in data[t]) or isinstance(data[t], pd.DataFrame)})

    close = close.dropna(how="all")
    if close.empty:
        raise ValueError("Price data could not be extracted from Yahoo Finance.")

    monthly_prices = close.resample("M").last().dropna(how="all")
    monthly_returns = monthly_prices.pct_change().dropna(how="all")
    return monthly_prices, monthly_returns


def _parse_ken_french_zip(url, value_column_name):
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        txt_name = zf.namelist()[0]
        raw_text = zf.read(txt_name).decode("latin-1")

    lines = raw_text.splitlines()

    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.fullmatch(r"\d{6},.*", stripped):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError(f"Could not locate monthly data table in {url}")

    for j in range(start_idx, len(lines)):
        stripped = lines[j].strip()
        if stripped == "" or stripped.startswith(" Annual") or stripped.startswith("Annual"):
            end_idx = j
            break
    if end_idx is None:
        end_idx = len(lines)

    csv_text = "\n".join(lines[start_idx:end_idx])
    df = pd.read_csv(io.StringIO(csv_text))
    first_col = df.columns[0]
    df = df.rename(columns={first_col: "Date"})

    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.set_index("Date")

    # Clean column names
    df.columns = [c.strip().replace(" ", "") for c in df.columns]

    # Convert percent to decimal
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0

    if value_column_name not in df.columns:
        raise ValueError(f"Expected column {value_column_name} not found in {url}. Found {df.columns.tolist()}")

    return df


@st.cache_data(show_spinner=False)
def fetch_factor_data(model_type):
    ff3 = _parse_ken_french_zip(FF3_URL, "RF")
    ff3 = ff3.rename(columns={"Mkt-RF": "Mkt_RF"})

    if model_type == "FF3":
        return ff3[["Mkt_RF", "SMB", "HML", "RF"]]

    mom = _parse_ken_french_zip(MOM_URL, "Mom")
    mom = mom[["Mom"]]
    merged = ff3.join(mom, how="inner")
    return merged[["Mkt_RF", "SMB", "HML", "Mom", "RF"]]


def portfolio_returns(monthly_returns, weights):
    common = [t for t in weights.keys() if t in monthly_returns.columns]
    if not common:
        raise ValueError("No valid tickers overlap with return data.")
    w = np.array([weights[t] for t in common], dtype=float)
    w = w / w.sum()
    ret = monthly_returns[common].mul(w, axis=1).sum(axis=1)
    return ret.rename("portfolio_return")


def compute_drawdown(return_series):
    wealth = (1 + return_series).cumprod()
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1
    return drawdown, drawdown.min()


def risk_metrics(monthly_total, monthly_excess, benchmark_excess=None):
    mean_monthly = monthly_total.mean()
    vol_monthly = monthly_total.std(ddof=1)
    annual_return = (1 + mean_monthly) ** 12 - 1
    annual_vol = vol_monthly * np.sqrt(12)

    sharpe = np.nan
    if monthly_excess.std(ddof=1) > 0:
        sharpe = (monthly_excess.mean() / monthly_excess.std(ddof=1)) * np.sqrt(12)

    var_95 = np.percentile(monthly_total, 5)
    cvar_95 = monthly_total[monthly_total <= var_95].mean() if np.any(monthly_total <= var_95) else np.nan

    downside = np.minimum(monthly_total, 0)
    lpsd_monthly = np.sqrt(np.mean(downside ** 2))
    lpsd_annual = lpsd_monthly * np.sqrt(12)

    drawdown_series, max_drawdown = compute_drawdown(monthly_total)

    beta = np.nan
    alpha_ann = np.nan
    if benchmark_excess is not None:
        aligned = pd.concat([monthly_excess, benchmark_excess], axis=1).dropna()
        aligned.columns = ["portfolio_excess", "benchmark_excess"]
        if len(aligned) > 2 and aligned["benchmark_excess"].var(ddof=1) > 0:
            beta = np.cov(aligned["portfolio_excess"], aligned["benchmark_excess"], ddof=1)[0, 1] / aligned["benchmark_excess"].var(ddof=1)
            alpha_monthly = aligned["portfolio_excess"].mean() - beta * aligned["benchmark_excess"].mean()
            alpha_ann = alpha_monthly * 12

    return {
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_vol,
        "Sharpe Ratio": sharpe,
        "VaR 95% (monthly)": var_95,
        "CVaR 95% (monthly)": cvar_95,
        "LPSD (annualized)": lpsd_annual,
        "Max Drawdown": max_drawdown,
        "Beta vs Benchmark": beta,
        "Alpha vs Benchmark (annualized)": alpha_ann,
        "Drawdown Series": drawdown_series,
    }


def run_factor_regression(asset_excess, factors, model_type):
    cols = ["Mkt_RF", "SMB", "HML"] + (["Mom"] if model_type == "FF4" else [])
    df = pd.concat([asset_excess.rename("excess_return"), factors[cols]], axis=1).dropna()
    if len(df) < 24:
        raise ValueError("Need at least 24 monthly observations after merging prices and factors.")

    y = df["excess_return"]
    X = sm.add_constant(df[cols])
    model = sm.OLS(y, X).fit()
    fitted = model.predict(X)
    residuals = y - fitted

    return model, df, fitted.rename("predicted_excess"), residuals.rename("residual")


def factor_contribution_table(model, df, model_type):
    cols = ["Mkt_RF", "SMB", "HML"] + (["Mom"] if model_type == "FF4" else [])
    contributions = {}
    for c in cols:
        contributions[c] = model.params[c] * df[c].mean() * 12
    contributions["Alpha"] = model.params["const"] * 12
    total = sum(contributions.values())
    out = pd.DataFrame({
        "Annual Contribution": pd.Series(contributions)
    })
    out["Share of Total"] = np.where(total != 0, out["Annual Contribution"] / total, np.nan)
    return out


def style_box_text(params, model_type):
    parts = []
    if params.get("SMB", 0) > 0.2:
        parts.append("small-cap tilt")
    elif params.get("SMB", 0) < -0.2:
        parts.append("large-cap tilt")

    if params.get("HML", 0) > 0.2:
        parts.append("value tilt")
    elif params.get("HML", 0) < -0.2:
        parts.append("growth tilt")

    mkt = params.get("Mkt_RF", 0)
    if mkt > 1.1:
        parts.append("aggressive market exposure")
    elif mkt < 0.8:
        parts.append("defensive market exposure")

    if model_type == "FF4":
        mom = params.get("Mom", 0)
        if mom > 0.2:
            parts.append("momentum exposure")
        elif mom < -0.2:
            parts.append("contrarian / anti-momentum exposure")

    return ", ".join(parts) if parts else "roughly market-like factor profile"


st.title("Factor-Based Portfolio & Alpha Analyzer")
st.caption("Decision-support app using Fama-French factor models, real market data, and risk metrics.")

with st.sidebar:
    st.header("Inputs")
    tickers_input = st.text_input("Tickers (comma separated)", value="AAPL,MSFT,NVDA")
    benchmark = st.text_input("Benchmark ticker", value="SPY")
    model_type = st.selectbox("Factor Model", ["FF3", "FF4"])
    weighting = st.selectbox("Portfolio weighting", ["Equal Weight", "Custom Weights"])
    start_date = st.date_input("Start date", value=date(2018, 1, 1))
    end_date = st.date_input("End date", value=date.today())

    raw_tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    if not raw_tickers:
        st.error("Enter at least one ticker.")
        st.stop()

    weights = {}
    if weighting == "Custom Weights":
        st.write("Enter weights that sum to 1.00")
        default_weight = round(1 / len(raw_tickers), 4)
        total_weight = 0.0
        for t in raw_tickers:
            w = st.number_input(f"Weight for {t}", min_value=0.0, max_value=1.0, value=float(default_weight), step=0.01, format="%.4f")
            weights[t] = w
            total_weight += w
        if total_weight <= 0:
            st.error("Weights must sum to a positive number.")
            st.stop()
    else:
        eq = 1 / len(raw_tickers)
        weights = {t: eq for t in raw_tickers}

    run = st.button("Run Analysis", type="primary")

if run:
    try:
        prices, returns = fetch_price_data(raw_tickers, start_date, end_date)
        benchmark_prices, benchmark_returns = fetch_price_data([benchmark], start_date, end_date)
        factors = fetch_factor_data(model_type)

        port = portfolio_returns(returns, weights)
        bench = benchmark_returns[benchmark].rename("benchmark_return")

        merged = pd.concat([port, bench, factors], axis=1, join="inner").dropna()
        if merged.empty:
            st.error("No overlapping observations between market data and factor data.")
            st.stop()

        merged["portfolio_excess"] = merged["portfolio_return"] - merged["RF"]
        merged["benchmark_excess"] = merged["benchmark_return"] - merged["RF"]

        model, reg_df, fitted, residuals = run_factor_regression(merged["portfolio_excess"], merged[["Mkt_RF", "SMB", "HML"] + (["Mom"] if model_type == "FF4" else [])], model_type)
        attrib = factor_contribution_table(model, reg_df, model_type)
        metrics = risk_metrics(merged["portfolio_return"], merged["portfolio_excess"], merged["benchmark_excess"])

        params = model.params.to_dict()
        style_text = style_box_text(params, model_type)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Annualized Alpha", f"{model.params['const']*12:.2%}")
        c2.metric("R-squared", f"{model.rsquared:.3f}")
        c3.metric("Annualized Return", f"{metrics['Annualized Return']:.2%}")
        c4.metric("Annualized Volatility", f"{metrics['Annualized Volatility']:.2%}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.2f}" if pd.notna(metrics["Sharpe Ratio"]) else "N/A")
        c6.metric("VaR 95% (monthly)", f"{metrics['VaR 95% (monthly)']:.2%}")
        c7.metric("CVaR 95% (monthly)", f"{metrics['CVaR 95% (monthly)']:.2%}")
        c8.metric("Max Drawdown", f"{metrics['Max Drawdown']:.2%}")

        st.info(f"**Economic interpretation:** The portfolio shows a **{style_text}**. Positive alpha suggests return unexplained by the chosen factor model, while negative alpha suggests underperformance after adjusting for systematic risks.")

        left, right = st.columns([1.1, 0.9])

        with left:
            st.subheader("Factor Loadings")
            loadings_cols = ["const", "Mkt_RF", "SMB", "HML"] + (["Mom"] if model_type == "FF4" else [])
            loadings = pd.DataFrame({
                "Coefficient": model.params[loadings_cols],
                "t-stat": model.tvalues[loadings_cols],
                "p-value": model.pvalues[loadings_cols],
            })
            st.dataframe(loadings.style.format({
                "Coefficient": "{:.4f}",
                "t-stat": "{:.3f}",
                "p-value": "{:.4f}"
            }), use_container_width=True)

            st.subheader("Factor Return Attribution")
            st.dataframe(attrib.style.format({
                "Annual Contribution": "{:.2%}",
                "Share of Total": "{:.2%}",
            }), use_container_width=True)

        with right:
            st.subheader("Portfolio Composition")
            weight_df = pd.DataFrame({"Ticker": list(weights.keys()), "Weight": list(weights.values())})
            st.dataframe(weight_df.style.format({"Weight": "{:.2%}"}), use_container_width=True)

            st.subheader("Benchmark Diagnostics")
            bench_df = pd.DataFrame({
                "Metric": ["Beta vs Benchmark", "Alpha vs Benchmark (annualized)", "Obs"],
                "Value": [
                    metrics["Beta vs Benchmark"],
                    metrics["Alpha vs Benchmark (annualized)"],
                    len(merged)
                ]
            })
            st.dataframe(bench_df.style.format({"Value": "{:.4f}"}), use_container_width=True)

        st.subheader("Actual vs Factor-Implied Excess Returns")
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        plot_df = pd.concat([reg_df["excess_return"], fitted], axis=1)
        ax1.plot(plot_df.index, plot_df["excess_return"], label="Actual Excess Return")
        ax1.plot(plot_df.index, plot_df["predicted_excess"], label="Model-Implied Excess Return")
        ax1.axhline(0, linewidth=1)
        ax1.legend()
        ax1.set_ylabel("Monthly Excess Return")
        st.pyplot(fig1)

        st.subheader("Cumulative Portfolio vs Benchmark")
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        cum_df = pd.DataFrame({
            "Portfolio": (1 + merged["portfolio_return"]).cumprod(),
            "Benchmark": (1 + merged["benchmark_return"]).cumprod(),
        })
        ax2.plot(cum_df.index, cum_df["Portfolio"], label="Portfolio")
        ax2.plot(cum_df.index, cum_df["Benchmark"], label=benchmark)
        ax2.legend()
        ax2.set_ylabel("Growth of $1")
        st.pyplot(fig2)

        st.subheader("Factor Exposure Bar Chart")
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        beta_names = ["Mkt_RF", "SMB", "HML"] + (["Mom"] if model_type == "FF4" else [])
        ax3.bar(beta_names, [model.params[b] for b in beta_names])
        ax3.axhline(0, linewidth=1)
        ax3.set_ylabel("Estimated Beta")
        st.pyplot(fig3)

        st.subheader("Drawdown")
        fig4, ax4 = plt.subplots(figsize=(10, 4))
        dd = metrics["Drawdown Series"]
        ax4.plot(dd.index, dd.values)
        ax4.axhline(0, linewidth=1)
        ax4.set_ylabel("Drawdown")
        st.pyplot(fig4)

        with st.expander("Methodology and limitations"):
            st.markdown(f"""
            **Model**
            - The app estimates a {model_type} regression of monthly portfolio excess returns on systematic factors.
            - FF3 includes market, size, and value. FF4 adds momentum.

            **Data**
            - Asset prices come from Yahoo Finance and are resampled to month-end adjusted close returns.
            - Factor returns come from Kenneth French's Data Library and are already expressed in monthly percent returns before conversion to decimals.

            **Decision-support use**
            - Alpha helps assess abnormal performance after adjusting for systematic risk.
            - Betas identify whether the portfolio behaves like a growth, value, large-cap, small-cap, momentum, or defensive strategy.
            - Risk metrics summarize downside exposure beyond standard deviation.

            **Limitations**
            - Factor loadings are sample-dependent and can change through time.
            - Monthly frequency smooths noise but can hide shorter-horizon dynamics.
            - Yahoo Finance data quality can occasionally vary across tickers and delistings.
            """)

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.write("Set your inputs in the sidebar and click **Run Analysis**.")
