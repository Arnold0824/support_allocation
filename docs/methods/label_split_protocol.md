# Label and Split Protocol

## Labels
| Label | Definition | Role |
|---|---|---|
| `unsuccessful` | `Fail` or `Withdrawn` vs `Pass` or `Distinction` | Primary label |
| `withdrawal` | `Withdrawn` vs all others | Retention sensitivity |
| `fail_only` | `Fail` vs all others | Academic performance sensitivity |

## Splits
| Split | Purpose | Implementation |
|---|---|---|
| `student_group` | Prevent same-student leakage across train/test | `src.splits.student_group_split` |
| `random` | Simple comparability baseline | `src.splits.random_row_split` |
| `temporal` | Mimic future-cohort deployment | hold out latest `code_presentation` |
| `leave-one-module-out` | Test cross-module deployment | `src.splits.leave_one_module_out_splits` |

## Default
Use `student_group` for baseline fairness. Use `temporal` and module splits for robustness.
