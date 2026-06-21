# Data Dictionary

## Raw Tables
| Table | Role |
|---|---|
| `studentInfo` | student demographics, prior education, studied credits, attempts, final result |
| `studentRegistration` | registration timing; `date_unregistration` is outcome-leaking and excluded from prediction |
| `studentAssessment` | scores, submission dates, banked assessments |
| `studentVle` | daily VLE clickstream summaries |
| `assessments` | assessment metadata, dates, weights |
| `courses` | module-presentation length |
| `vle` | VLE resource metadata |

## Engineered Unit
One row per `(code_module, code_presentation, id_student)`.

## Sensitive / Quasi-Sensitive Grouping Variables
- `gender`
- `disability`
- `imd_band`
- `highest_education`
- `age_band`
- `region`

## Leakage Exclusion
`date_unregistration` must not enter predictive features because it is directly tied to withdrawal outcome.
