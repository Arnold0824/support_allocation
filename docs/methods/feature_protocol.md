# Feature Protocol

## Feature Sets
| Feature Set | Definition | Purpose |
|---|---|---|
| `full` | demographics, social/proxy variables, registration timing, VLE, assessment | upper-bound predictive baseline |
| `sensitive_removed` | remove `gender`, `disability`, `imd_band` | test fairness through unawareness |
| `proxy_controlled` | remove sensitive attributes and social proxy variables | test reliance on social background information |
| `behavior_only` | module/presentation plus VLE and assessment features | test whether learning behaviour alone encodes disadvantage |
| `behavior_plus_registration` | behavior-only plus `date_registration` | proxy leakage sensitivity |

## Early Windows
VLE windows: day 0, 30, 60, 90.

Assessment windows: due by day 60 and day 90.

## Forbidden Feature
`date_unregistration` is excluded from all feature sets.
