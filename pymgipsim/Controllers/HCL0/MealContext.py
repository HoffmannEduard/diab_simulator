import math

from pymgipsim.Utilities.units_conversions_constants import UnitConversion


class MealContext:
    """
    Verwaltet bekannte Mahlzeitenereignisse und modelliert
    deren gastrointestinale Absorption nach ExtHovorka.

    Keine Insulindosierung und keine Safety-Entscheidungen.
    """

    def __init__(
        self,
        meal_events=None,
        AG=None,
        tmaxG=None,
        tmaxGFast=None,
        start_time_min=0.0,
    ):
        self.AG = float(AG)
        self.tmaxG = float(tmaxG)
        self.tmaxGFast = float(tmaxGFast)

        if not 0.0 <= self.AG <= 1.0:
            raise ValueError("AG muss zwischen 0 und 1 liegen.")

        if self.tmaxG <= 0 or self.tmaxGFast <= 0:
            raise ValueError("Absorptionszeitkonstanten müssen positiv sein.")

        # Ereignisverwaltung
        self._scheduled_meals = sorted(
            meal_events or [],
            key=lambda event: event[0]
        )
        self.observed_meals = []
        self._next_meal_index = 0

        # Gastrointestinale Kompartimente [mmol]
        self.D1Slow = 0.0
        self.D2Slow = 0.0
        self.D1Fast = 0.0
        self.D2Fast = 0.0

        self.last_update_time = float(start_time_min)

    def observe_meals(self, current_time_min):
        """
        Registriert nur Ereignisse, deren Startzeit erreicht ist.
        """
        current_time_min = float(current_time_min)

        while self._next_meal_index < len(self._scheduled_meals):
            event = self._scheduled_meals[self._next_meal_index]

            if event[0] > current_time_min:
                break

            self.observed_meals.append(event)
            self._next_meal_index += 1

    @staticmethod
    def _advance_compartments(D1, D2, u, tau, dt):
        """
        Exakte Fortschreibung zweier serieller Kompartimente
        bei konstanter Eingangsrate u [mmol/min].

        u enthält bereits die Bioverfügbarkeit AG.
        """
        e = math.exp(-dt / tau)
        x = dt / tau

        D1_new = e * D1 + u * tau * (-math.expm1(-x))

        D2_new = (
            e * (D2 + D1 * x)
            + u * tau * (1.0 - e * (1.0 + x))
        )

        return D1_new, D2_new

    def _input_rates(self, time_min):
        """
        Ermittelt die aktuellen Zufuhrraten [mmol/min]
        aus allen bereits bekannten Ereignissen.
        """
        u_slow = 0.0
        u_fast = 0.0

        for start, carbs_g, meal_type, duration in self.observed_meals:
            if duration <= 0:
                raise ValueError("Ereignisdauer muss positiv sein.")

            if start <= time_min < start + duration:
                carbs_mmol = float(
                    UnitConversion.glucose.g_glucose_to_mmol(carbs_g)
                )
                rate = carbs_mmol / duration

                if meal_type == "Meal":
                    u_slow += rate
                elif meal_type == "Snack":
                    u_fast += rate
                else:
                    raise ValueError(
                        f"Unbekannter Mahlzeitentyp: {meal_type}"
                    )

        return u_slow, u_fast

    def update(self, current_time_min):
        """
        Fortschreibung bis zum aktuellen Zeitpunkt.

        Ereignisstarts und -enden teilen das Intervall
        in Abschnitte mit konstanten Zufuhrraten.
        """
        current_time_min = float(current_time_min)
        previous_time = self.last_update_time

        if current_time_min < previous_time:
            raise ValueError(
                "MealContext kann nicht rückwärts aktualisiert werden."
            )

        if current_time_min == previous_time:
            return

        # Alle Wechselpunkte innerhalb des Intervalls
        boundaries = [previous_time, current_time_min]

        for start, carbs_g, meal_type, duration in self.observed_meals:
            end = start + duration

            if previous_time < start < current_time_min:
                boundaries.append(start)

            if previous_time < end < current_time_min:
                boundaries.append(end)

        boundaries = sorted(set(boundaries))

        for t0, t1 in zip(boundaries[:-1], boundaries[1:]):
            dt = t1 - t0
            midpoint = (t0 + t1) / 2.0

            u_slow, u_fast = self._input_rates(midpoint)

            self.D1Slow, self.D2Slow = self._advance_compartments(
                self.D1Slow,
                self.D2Slow,
                self.AG * u_slow,
                self.tmaxG,
                dt,
            )

            self.D1Fast, self.D2Fast = self._advance_compartments(
                self.D1Fast,
                self.D2Fast,
                self.AG * u_fast,
                self.tmaxGFast,
                dt,
            )

        self.last_update_time = current_time_min

    def get_context(self):
        """Gibt ausschließlich bekannte Ereignisse zurück."""
        return tuple(self.observed_meals)

    def get_absorption_features(self):
        """Berechnet die abgeleiteten Absorptionsgrößen."""
        gut_glucose_mmol = (
            self.D1Slow + self.D2Slow
            + self.D1Fast + self.D2Fast
        )

        glucose_appearance_mmol_min = (
            self.D2Slow / self.tmaxG
            + self.D2Fast / self.tmaxGFast
        )

        return {
            "D1Slow_mmol": self.D1Slow,
            "D2Slow_mmol": self.D2Slow,
            "D1Fast_mmol": self.D1Fast,
            "D2Fast_mmol": self.D2Fast,
            "gut_glucose_mmol": gut_glucose_mmol,
            "glucose_appearance_mmol_min": glucose_appearance_mmol_min,
        }