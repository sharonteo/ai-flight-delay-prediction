# Can AI Help Predict Flight Delays?

With a background in transportation analytics at FedEx, I wanted to test whether AI could help build a machine-learning model for a problem every traveler understands: **will this flight arrive at least 15 minutes late?**

This project uses 607,577 U.S. domestic flights reported to the Bureau of Transportation Statistics for June 2026. It deliberately uses only information available before scheduled departure.

![Daily delay rate](results/daily_delay_rate.png)

## The result that surprised me

A model that predicts **“on time” for every flight** achieves **77.8% accuracy**—but catches **none of the delayed flights**. That makes accuracy a misleading headline metric.

On a forward-looking test covering June 24–30, the Random Forest:

- Caught **74.3%** of delayed flights
- Had **32.5% precision**
- Improved PR-AUC from the 22.2% baseline to **41.0%**
- Demonstrated the operational trade-off: catching more delays also creates more false warnings

![Model comparison](results/model_comparison.png)

## Data

Source: [Bureau of Transportation Statistics — Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ)

Selected fields:

- `DAY_OF_WEEK`, `FL_DATE`, `OP_UNIQUE_CARRIER`
- `ORIGIN`, `DEST`
- `CRS_DEP_TIME`, `CRS_ARR_TIME`, `CRS_ELAPSED_TIME`, `DISTANCE`
- `ARR_DEL15`, `CANCELLED`, `DIVERTED`

The raw BTS CSV is not committed. Download June 2026 with those fields and save it as `data/BTS_Flights.csv`.

## Leakage prevention

The model does **not** use actual departure or arrival times, departure delay, taxi time, delay causes, or any other information learned after operations begin. Cancelled and diverted flights are excluded because `ARR_DEL15` is undefined for those records.

The split is chronological:

- Training: June 1–23, 2026
- Test: June 24–30, 2026

This is more realistic than randomly mixing later flights into training data.

## Models

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 60.0% | 32.5% | 74.3% | 45.2% | 71.0% | 41.0% |
| Logistic regression | 49.6% | 28.4% | 83.8% | 42.5% | 69.4% | 38.4% |
| Predict-all-on-time baseline | 77.8% | 0.0% | 0.0% | 0.0% | 50.0% | 22.2% |

![Confusion matrix](results/confusion_matrix.png)

## What mattered most

Scheduled departure and arrival hour were the strongest feature groups, followed by carrier and airport information. Feature importance describes what the model used; it does not establish causation.

![Feature importance](results/feature_importance.png)

## Where AI helped—and where judgment was required

| AI accelerated | Data-science judgment |
|---|---|
| Drafting preprocessing and modeling code | Defining the prediction point |
| Suggesting candidate metrics | Excluding post-departure leakage |
| Generating chart code | Choosing a chronological holdout |
| Explaining precision and recall | Interpreting false-warning costs |

## Run the project

```bash
pip install -r requirements.txt
python model_flights.py
```

Or open [`flight_delay_prediction.ipynb`](flight_delay_prediction.ipynb).

## Limitations

- One month is enough for a clear demonstration, not production deployment.
- Weather, airport congestion, inbound-aircraft status and network propagation are absent.
- Feature importance is predictive, not causal.
- A real alerting threshold must reflect how many warnings travelers or operators can tolerate.

