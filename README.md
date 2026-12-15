# Imputing Across Surveys: Flexible Work Hours and Voting with a Support Vector Machine

Course project for Machine Learning for Public Policy (PPHA 30545) at the University of Chicago Harris School of Public Policy.

**Question:** Is having flexible work hours associated with being more likely to vote? No single survey asks both questions, so answering it takes data fusion: predict flexible work for the people in a voting survey, then correct the regression for the errors in that prediction.

**Data:** Two teaching datasets built on Current Population Survey supplements (Voting and Registration; Work Schedules), 5,000 people each. Each person has either the voting variable or the work variable, never both. Shared predictors: age, sex, race, Hispanic origin, citizenship and education. The data are semi-synthetic, built for teaching, so the size of the effect is illustrative; the method is the point.

**Approach:**
1. Align categories that appear in only one file (citizenship, race) and one-hot encode
2. Scale age to [0, 1], and apply the work file's scaling to the voting file so the model sees the same scale
3. Tune a support vector machine over 4 kernels × 4 values of C (16 settings) with 5-fold cross-validation
4. Impute flexible work into the voting data
5. Regress voting on imputed flexible work, age, age² and sex (linear probability model)
6. Correct the coefficient for misclassification bias following Lewbel (2007): divide it by the scaling factor M(a, b), where a is the share imputed as flexible and b is the SVM's CV error

## Results

| Step | Result |
|---|---|
| Best SVM (linear kernel, C = 5) | 5-fold CV error 13.84% |
| Share imputed as flexible | 54.9% |
| OLS coefficient on flexible work | +0.321 (SE 0.017) |
| Misclassification factor M(a, b) | 0.717 |
| Corrected coefficient | 0.448 |

C = 5 and C = 10 tie with a linear kernel; I chose C = 5 as the less strict model with the same error.

The correction makes the estimate larger, but it is probably still overstated. The imputation errors are not random, because flexible work was predicted from the same demographics that enter the regression. And education, which predicts both flexible work and voting, is left out of the regression, so the imputed work variable absorbs part of its effect.

The full analysis is in [`Flexible_Work_Voting_SVM.ipynb`](Flexible_Work_Voting_SVM.ipynb).

## References

Lewbel, A. (2007). Estimation of average treatment effects with misclassification. *Econometrica*, 75(2), 537–551. https://doi.org/10.1111/j.1468-0262.2006.00756.x

Aigner, D. J. (1973). Regression with a binary independent variable subject to errors of observation. *Journal of Econometrics*, 1(1), 49–59.

## Running it

The data files are not included in this repo. To re-run the notebook, place `Data-Vote.csv` and `Data-Work.csv` in a `data/` folder next to the notebook. You'll need Python with pandas, numpy, scikit-learn and statsmodels.
