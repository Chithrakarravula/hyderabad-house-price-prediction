# Hyderabad House Price Prediction

Predicts the price (in lakhs of rupees) of apartments, villas and independent houses in Hyderabad from area, location, number of bedrooms, property type and construction status. The project covers the full data science workflow: SQL analysis, data cleaning, target-leakage detection, outlier handling, model comparison with cross-validation, and error analysis.

> **Status:** the analysis and modeling are complete. Model explanation (SHAP) and a web app are still to come (see [Next steps](#next-steps)).

## Results

Out-of-fold predictions on 1,710 homes (5-fold cross-validation, so every home is predicted by a model that has not seen it):

| Model | R² | MAE (lakhs) | Median error |
|---|---|---|---|
| Baseline (always predict the median) | -0.079 | 99.5 | 39.9% |
| Ridge regression | 0.689 | 43.1 | 13.3% |
| Random Forest | 0.706 | 44.5 | 15.0% |
| **XGBoost (default settings)** | **0.741** | **40.9** | 13.4% |
| XGBoost (tuned) | 0.733 | 41.5 | 13.3% |

- XGBoost with default settings is the final model. Tuning did not improve the lakh-scale metrics, so the simpler version was kept.
- A typical prediction is off by about 13%, compared with about 40% for the baseline.

### Where the model works and where it does not
Evaluated on 342 held-out homes (80/20 split):

| Property type | Homes | MAE (lakhs) | Median error |
|---|---|---|---|
| Apartment | 286 | 19.7 | **10.4%** |
| Independent House | 23 | 50.4 | 30.4% |
| Villa | 31 | 196.0 | 26.8% |

Independent Floor is not shown because only 2 homes fell in the test set.

By price band, the median error is 7 to 13% for the cheapest three quarters of homes and 17.6% for the most expensive quarter (MAE 110.5 lakhs).

The worst predictions are almost all luxury villas. Their price probably depends on land size, and the dataset has only one area column (likely built-up area), so the model cannot see what drives their price.

## Data
- Source: Kaggle Hyderabad house price dataset ([add the dataset link here](https://www.kaggle.com)), 3,660 listings with title, location, price (in lakhs), rate per sq ft, area (sq ft) and building status.
- The CSV is not included in this repository. Download it from Kaggle and place it in your Google Drive (see [How to run](#how-to-run)).

## Method

1. **Scope:** 44% of the listings are residential plots, which have no bedrooms and different price drivers, so they were dropped. This leaves 2,040 BHK homes (apartments, villas, independent houses and floors).
2. **Target leakage:** `rate_persqft` equals price divided by area (median ratio exactly 1.0). Using it as an input would let the model read the answer, so it is excluded. The same applies to price per sq ft derived from the price.
3. **Duplicates:** 326 exact duplicate listings (16%) were removed, leaving 1,714 homes. Without this, identical rows could appear in both training and test data and inflate the scores. (The data has no listing ID, so some of these could be genuinely identical units. Removing them is the more conservative choice.)
4. **Outliers:** price is right-skewed (mean 163 vs median 95 lakhs), so the models are trained on log(price). Homes above 60,000 per sq ft and apartments above 30,000 per sq ft (4 rows) were removed as likely data errors or land-value listings. For example, a 2 BHK apartment in Ameenpur was listed at about 50,000 per sq ft, roughly ten times the apartment median. This leaves **1,710 homes**.
5. **Features:** location, property type, building status, bedrooms, area, and log(area). Locations are one-hot encoded, with locations that have fewer than 5 listings grouped together (250 locations, and 164 of them have fewer than 5 listings). All encoding happens inside the cross-validation pipeline, so nothing leaks from validation data.
6. **Models:** baseline, Ridge, Random Forest and XGBoost, compared with 5-fold cross-validation, then evaluated on out-of-fold predictions.

### Experiments
- **Hyperparameter tuning** (randomized search, 40 candidates): improved the log-scale error slightly (0.293 to 0.287) but not the lakh-scale metrics (R² 0.733 vs 0.741 for default settings).
- **Target encoding for location** instead of one-hot: worse (R² 0.695 vs 0.733, MAE 46.5 vs 41.5 lakhs), so one-hot encoding was kept.

### SQL analysis
The cleaned data was loaded into SQLite and queried with `GROUP BY` / `HAVING`, subqueries, and a CTE with a `RANK()` window function. Some findings:
- Kokapet is the most expensive locality per sq ft (about 10,656 per sq ft, 65 listings).
- Apartments make up 79.6% of the homes at about 6,561 per sq ft on average, while villas average about 10,158 per sq ft.

## Repository structure
```
hyderabad-house-price-prediction/
├── notebooks/
│   └── house_price_prediction.ipynb    # EDA, SQL, cleaning, modeling, error analysis
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run
The notebook runs in Google Colab.

1. Download the dataset from Kaggle (link above).
2. Upload the CSV to a folder called `house-price-project` in your Google Drive and name it `Hyderabad_House_price.csv`.
3. Open `notebooks/house_price_prediction.ipynb` in Google Colab.
4. Run **Runtime, Run all**. The path in the first cell is `/content/drive/MyDrive/house-price-project/Hyderabad_House_price.csv`, so change it if you saved the file elsewhere.

To run it locally instead, install the dependencies with `pip install -r requirements.txt`, remove the Google Drive lines and point `CSV` at your local file.

## Limitations
- The dataset has about 1,700 usable homes and one area column. For villas and independent houses, price depends heavily on land size, which is not in the data, so their predictions are much less reliable than apartments.
- Listing prices are asking prices, not transaction prices, and there is no date column, so the data cannot capture market changes over time.
- Duplicate removal is based on matching columns, because there is no listing ID.
- The data comes from one source and one time period, so the results should not be generalized to other cities or years.

## Next steps
- Explain the model with SHAP (which features drive the price)
- Save the final pipeline and build a Streamlit app: enter area, bedrooms, location, property type and status, and get a price estimate with a range
- Deploy the app on Hugging Face Spaces
- Report a wider prediction range for villas and independent houses

## Tech stack
Python, pandas, NumPy, SQLite, scikit-learn, XGBoost, matplotlib, seaborn, Google Colab

## License
Released under the [MIT License](LICENSE). The dataset has its own terms on Kaggle.

## Author
**Chithra Karravula**
- GitHub: [Chithrakarravula](https://github.com/Chithrakarravula)
- LinkedIn: [ADD-YOUR-LINKEDIN-URL](ADD-YOUR-LINKEDIN-URL)
