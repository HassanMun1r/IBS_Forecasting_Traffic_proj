"""Who owns which method: one baseline and one model per member, all model types different (group agreement)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Assignment:
    member: str
    baseline: str
    model: str
    model_family: str
    notebook: str


ASSIGNMENTS = (
    Assignment("Hassan", "Seasonal naive", "DHR-ARIMA", "Regression with ARIMA errors (Fourier + calendar + COVID)",
               "01_hassan_dhr_arima.ipynb"),
    Assignment("Sher", "Naive", "ETS", "Exponential smoothing (Holt-Winters, weekly seasonality)",
               "02_sher_ets.ipynb"),
    Assignment("Maryam", "4-week seasonal average", "SARIMA", "Seasonal ARIMA (Box-Jenkins)",
               "03_maryam_sarima.ipynb"),
    Assignment("Kethan", "Yearly seasonal naive", "Gradient boosting", "Machine learning (histogram gradient boosting)",
               "04_kethan_gradient_boosting.ipynb"),
)


def owner_folder(member: str) -> str:
    """'Sher' -> 'sher' (the member's folder under output/)."""
    return member.lower().replace(" ", "")
