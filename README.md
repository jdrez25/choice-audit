# Which profile moved the estimate?

I changed the age and session length on a video appointment. Why did that move the estimate of how much people preferred to see a therapist in person?

In my survey, 20 people each chose a therapist from four profiles, four times. When I went back through the records, four of the 16 profiles differed across versions. I kept all 80 choices fixed and fit the model for every combination of those changes.

Profile 12 offered a video appointment in every version. At a penalty of 1, its age and duration labels accounted for **46% of the drop in the fitted in-person coefficient** between the final regression table and the suggested design.

## How a video appointment affects the in-person coefficient

The model estimates all nine coefficients together. Reassigning a profile's duration and relative age changes how much of its popularity the fit attributes to those terms. That can change the coefficient on format, even when the format itself stays fixed.

| Profile | Final table | Suggested design | Average change in the in-person coefficient |
| ---: | --- | --- | ---: |
| 4 | 60 minutes | 30 minutes | −0.1709 |
| 12 | Within 20 years, 60 minutes | Similar age, 30 minutes | **−0.3804** |
| 13 | $50, in person, 60 minutes | $150, video, 45 minutes | −0.1868 |
| 14 | Video | In person | −0.0913 |
| **Total** | **+1.3038** | **+0.4744** | **−0.8294** |

Changing profile 12 first moves the coefficient by −0.1610. Changing it last moves it by −0.5992. The table averages each profile's contribution across **all 24 orders**. These are Shapley values for the change in a fitted coefficient. For a given profile, each subset of $k$ earlier changes has weight $1/(4\binom{3}{k})$. [The audit](audit.py) uses just 16 fits to evaluate the full set of orders.

Three codings appear in the source records. The written list differs from the final table only for profile 12. The 13 other combinations serve as sensitivity checks. The historical questionnaire remains uncertain.

## Reproduce the audit

With Python 3.12, run the following from this directory.

```sh
python -m pip install -r requirements.txt
python audit.py
python audit.py --penalty 0.1
python -m unittest -v
```

The output includes the three recorded designs, the coefficient ranges across the 16 fits and the contribution of each disputed profile. At the default penalty of 1, **five of nine** coefficients change sign across the 16 codings. The in-person term stays positive. Reducing the penalty to 0.1 moves that term to **−0.6320** under the suggested design. The 46% figure applies only to the default fit.

## How the estimator works

[The solver](logit.py) normalizes the four utilities separately in each set. For choice counts $c_{sj}$ and features $x_{sj}$, it minimizes

$$
-\sum_{s,j} c_{sj}\log\left(\frac{\exp(x_{sj}^{T}\beta)}
{\sum_k\exp(x_{sk}^{T}\beta)}\right) + \frac{\lambda}{2}\lVert\beta\rVert_2^2.
$$

The data term is a sum over all choices. The gradient uses expected minus observed feature totals. The Hessian is the sum of the within-set feature covariance matrices weighted by set counts, plus $\lambda I$. A positive penalty makes the Hessian positive definite. The solver uses a linear solve and backtracking, stopping when the largest absolute gradient component falls below $10^{-8}$.

[The tests](test_audit.py) check derivatives by central differences, compare all 16 default fits with an independent SciPy root solve and verify the subset weights by explicitly walking all 24 orders. Only the tests need SciPy.

## Source and limits

[The data](profiles.csv) are aggregate counts and profile attributes reconstructed from my 2023 survey notes (pp. 3–4) and the written profile list in the research outline. The separate overall-favorite question and assigned ratings are excluded. The original project used ratings and linear regression. This is a later reanalysis of the counts. It includes no individual response records.

Reference categories are $150, a different race, video, within 40 years, a different gender and 60 minutes. Relative-age categories preserve the survey's overlapping labels. Price is categorical. All coefficients are on the log relative-odds scale and depend on these reference choices under regularization.

The same people answered four times. Aggregation is sufficient for this pooled fit but loses the links between a person's answers. These ranges measure coding sensitivity. They provide no sampling intervals, clinical conclusions or evidence about actual bookings.
