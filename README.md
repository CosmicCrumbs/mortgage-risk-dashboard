# Mortgage risk dashboard

How do changes in delinquency rates affect expected credit losses? This interactive Streamlit app follows 50,000 synthetic loans from five origination years through a six-state Markov model. It estimates loan-level credit losses. Pricing mortgage-backed securities and modelling tranche cash flows are outside its scope.

## Example results

The default generator uses seed 42 and produces 1.25 million observations, including origination and 24 monthly updates. With loss given default set to 35%, the full synthetic portfolio gives the following results.

| Scenario | Transition weight | Expected loss | Share of simulated balance |
| --- | ---: | ---: | ---: |
| Base | 1.00× | $443.62M | 2.37% |
| Adverse | 1.35× | $527.22M | 2.81% |
| Severely adverse | 1.75× | $631.69M | 3.37% |

The severe scenario adds about one percentage point of expected loss relative to the base case. The multipliers are illustrative assumptions applied to transition weights before each row is normalized.

## Run locally

Use Python 3.11–3.13. From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first run builds the synthetic panel in `data/synthetic_loans.parquet`. No external dataset, API key or login is required. Choose a vintage, change the stress scenario or vary loss given default in the sidebar. The scenario comparison always uses the full portfolio.

## Model

- [Data generation](scripts/data_gen.py) simulates current loans, three stages of delinquency, default and prepayment. Default and prepayment are absorbing states.
- [Transition estimation](scripts/markov.py) normalizes observed transition counts by starting state. For transient block Q and exit block R, the matrix (I − Q)⁻¹R gives eventual default and prepayment probabilities.
- [Loss calculation](scripts/losses.py) multiplies each loan’s probability of default by its simulated balance and loss given default. The app aggregates those estimates by vintage, credit score and loan-to-value bucket.

## Assumptions and checks

The model assumes fixed transition probabilities within each scenario. The synthetic balances use simplified amortization and remain in the snapshot after a loan exits. Already-defaulted loans have default probability one, and prepaid loans have probability zero. The loss totals include defaults that have already occurred. These results illustrate the model and have not been validated against observed mortgage performance.

Run the model checks with `python -m unittest discover -s tests`.
