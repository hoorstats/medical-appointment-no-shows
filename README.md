# Medical Appointment No-Shows Analysis

Which factors are associated with patients missing their medical appointments?

## Data
[Medical Appointment No Shows (Kaggle)](https://www.kaggle.com/datasets/joniarroba/noshowappointments), May 2016: 110,527 appointments. Download `KaggleV2-May-2016.csv` from Kaggle.

## Method
- **Cleaning:** no missing values or duplicate appointment IDs. Removed 6 records with invalid age and 5 with negative waiting time, leaving **110,516** rows.
- **Feature:** `WaitDays` = appointment date − scheduling date.
- **Tests:** Chi-square with Cramér’s V, Mann-Whitney U.
- **Model:** logistic regression with waiting time as categories (reference: same day).

## Key findings
Overall no-show rate: **20.19%**

| Waiting time | No-show rate | Odds ratio (95% CI) |
|---|---|---|
| Same day | 4.6% | reference |
| 1–3 days | 22.9% | 6.82 (6.41–7.26) |
| 4–7 days | 25.2% | 8.68 (8.15–9.24) |
| 8–14 days | 30.5% | 10.77 (10.10–11.49) |
| 15+ days | 32.7% | 12.34 (11.65–13.08) |

- **Waiting time** had the strongest association among the tested factors (χ² = 9622.5, p < 0.001, V = 0.295). Median wait: 11 days for no-shows vs 2 days for attendees.
- **Age:** highest no-show rate at 13–17 (26.6%), lowest at 60+ (15.3%).
- **Gender:** no significant difference (p = 0.175).
- **SMS:** after adjusting for waiting-time categories and other variables, receiving an SMS was associated with lower odds of no-show (OR = 0.768, 95% CI 0.741–0.796).

### A modelling lesson
The raw no-show rate was higher with SMS (27.6% vs 16.7%). A model treating waiting time as linear kept that direction (OR = 1.42). Using waiting-time categories reversed it (OR = 0.768), and pseudo R² rose from 0.04 to 0.111. No same-day appointment received an SMS.

## Recommendations
1. Shorten waiting times where possible.
2. Reconfirm appointments booked well in advance.
3. Pilot wider SMS reminders and measure the change in no-show rate.

## Limitations
- Observational data: associations, not causation.
- Repeat patients mean observations are not fully independent.
- The model explains a limited part of no-show behaviour.
- Data covers a short period and may not generalize to other health systems.

## How to run
```bash
pip install pandas numpy scipy statsmodels
python no_show_analysis.py KaggleV2-May-2016.csv
```
Outputs: `cleaned_appointments.csv` and `results.json`.
