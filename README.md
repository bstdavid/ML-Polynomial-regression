Project 3 – Polynomial Regression (Simple & Multiple)
Machine Learning with Fitbit Data
Install dependencies
bashpip3 install numpy pandas matplotlib scikit-learn seaborn
Dataset
Place ml_fitbit.csv in the project root before running any script.

Running the scripts
Simple Regression – Manual (no built-ins):
bashpython3 regresie_simpla_manual.py
Simple Regression – Scikit-learn:
bashpython3 regresie_simpla_sklearn.py
Multiple Regression – Manual (no built-ins):
bashpython3 regresie_multipla_manual.py
Multiple Regression – Scikit-learn:
bashpython3 regresie_multipla_sklearn.py

What each script does
ScriptTypeMethodregresie_simpla_manual.pyUnivariateVandermonde matrix + least squaresregresie_simpla_sklearn.pyUnivariatePolynomialFeatures + LinearRegressionregresie_multipla_manual.pyBivariateCustom monomial matrix + least squaresregresie_multipla_sklearn.pyBivariatePolynomialFeatures + LinearRegression

Targets & Predictors

Calories → predictors: TotalSteps, TotalTimeInBed, SedentaryMinutes, TotalMinutesAsleep
TotalMinutesAsleep → predictors: TotalTimeInBed, SedentaryMinutes, TotalSteps, Calories

Predictors selected based on the correlation matrix.

Polynomial degrees

Simple regression: degrees 1 to 8
Multiple regression: degrees 1 to 3

Metrics reported
R², SSE, MSE, RMSE, MAE, execution time (ms)

Output files
Each script saves .png charts automatically:

Simple regression: 2×4 subplot grid per predictor pair
Multiple regression: 3D surface plots per degree
heatmap_corelatie.png – correlation heatmap (sklearn scripts only)
