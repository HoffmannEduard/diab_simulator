
from dataclasses import dataclass
import math


@dataclass
class MealAccount:
    start: float
    expires: float
    budget_U: float
    used_U: float = 0.0


class MealInsulinBudget:
    """
    Passive Verwaltung mahlzeitenbezogener Insulinbudgets.

    Keine Safety-Entscheidung und keine Mitigation.
    """

    def __init__(self, carb_insulin_ratio, horizon_min=240.0):
        self.icr = float(carb_insulin_ratio)
        self.horizon_min = float(horizon_min)

        if not math.isfinite(self.icr) or self.icr <= 0:
            raise ValueError("ICR muss positiv und endlich sein.")

        if not math.isfinite(self.horizon_min) or self.horizon_min <= 0:
            raise ValueError("Budgetfenster muss positiv sein.")

        self._accounts = []
        self._n_observed = 0

        self.uncovered_extra_U = 0.0
        self.last_delivery_uncovered_U = 0.0

    def observe(self, observed_meals, now_min):
        """Erzeugt für jede neu beobachtete Mahlzeit ein Budget."""

        meals = list(observed_meals)

        if len(meals) < self._n_observed:
            raise ValueError("Mahlzeitenhistorie wurde zurückgesetzt.")

        for event in meals[self._n_observed:]:
            start, carbs_g, meal_type, duration = event

            start = float(start)
            carbs_g = float(carbs_g)
            duration = float(duration)

            if not all(map(math.isfinite, (start, carbs_g, duration))):
                raise ValueError("Ungültiges Mahlzeitenereignis.")

            if carbs_g < 0 or duration <= 0:
                raise ValueError("Ungültige Mahlzeit.")

            if start > now_min:
                raise ValueError("Zukünftige Mahlzeit beobachtet.")

            self._accounts.append(
                MealAccount(
                    start=start,
                    expires=start + max(duration, self.horizon_min),
                    budget_U=carbs_g / self.icr,
                )
            )

        self._n_observed = len(meals)
        self._accounts.sort(key=lambda meal: meal.start)

    def remaining_U(self, now_min):
        """Verbleibendes Budget aller aktiven Mahlzeiten."""

        return sum(
            max(0.0, meal.budget_U - meal.used_U)
            for meal in self._accounts
            if meal.start <= now_min < meal.expires
        )

    @staticmethod
    def extra_insulin_U(rate_mU_min, basal_mU_min, dt_min):
        """Überbasale Insulinmenge im betrachteten Intervall."""

        return (
            max(0.0, float(rate_mU_min) - float(basal_mU_min))
            * float(dt_min)
            / 1000.0
        )

    def snapshot(self, now_min, proposed_rate_mU_min,
                 basal_rate_mU_min, dt_min):
        """Bewertet die Anforderung, ohne das Budget zu verändern."""

        proposed_extra_U = self.extra_insulin_U(
            proposed_rate_mU_min,
            basal_rate_mU_min,
            dt_min,
        )

        remaining = self.remaining_U(now_min)

        return {
            "meal_budget_remaining_U": remaining,
            "proposed_extra_U": proposed_extra_U,
            "meal_budget_shortfall_U": max(
                0.0, proposed_extra_U - remaining
            ),
            "meal_budget_exceeded": proposed_extra_U > remaining + 0.01,
        }

    def record_delivery(self, now_min, delivered_rate_mU_min,
                        basal_rate_mU_min, dt_min):
        """Verbraucht das Budget anhand tatsächlich abgegebenen Insulins."""

        extra_U = self.extra_insulin_U(
            delivered_rate_mU_min,
            basal_rate_mU_min,
            dt_min,
        )

        pending_U = extra_U

        # Älteste noch aktive Mahlzeit zuerst
        for meal in self._accounts:
            if meal.start <= now_min < meal.expires:
                available_U = max(0.0, meal.budget_U - meal.used_U)
                debit_U = min(available_U, pending_U)

                meal.used_U += debit_U
                pending_U -= debit_U

                if pending_U <= 1e-12:
                    break

        # Überschreitung nur diagnostisch erfassen
        self.last_delivery_uncovered_U = pending_U
        self.uncovered_extra_U += pending_U

        return pending_U
