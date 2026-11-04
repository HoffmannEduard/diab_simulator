
import unittest

from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
)


class TestMealIntegration(unittest.TestCase):
    """
    Integrationstest für die vollständige Verarbeitung
    einer Mahlzeit über zwei Regelungsschritte.

    Prüft die Zusammenarbeit von MealContext,
    MealInsulinBudget, Safety Wrapper und CSV-Logging.
    """

    def test_meal_context_budget_and_delivery(self):
        # --------------------------------------------------
        # Testkonfiguration
        # --------------------------------------------------

        basal = 1000.0 / 60.0

        wrapper = SimpleSafetyWrapper(
            patient_idx=0,
            tmaxI=60.0,
            basal_rate_U_hr=1.0,
            correction_factor=40.0,
            carb_insulin_ratio=10.0,
            target_bg_mg_dl=110.0,
            meal_events=[
                (0.0, 60.0, "Meal", 15.0),
            ],
            AG=0.8,
            tmaxG=40.0,
            tmaxGFast=20.0,
            intervention_enabled=True,
            heart_rate_signal=[70.0] * 300,
            HRrest=60.0,
            HRmax=160.0,
            sampling_time_min=1.0,
            start_time_min=0.0,
        )

        # --------------------------------------------------
        # Schritt 1: Mahlzeit zum Zeitpunkt t = 0
        # --------------------------------------------------

        wrapper.observe_meals(current_time_min=0.0)

        wrapper.observe(
            bg_mg_dl=110.0,
            interval_minutes=5,
        )

        delivered_0 = wrapper.evaluate(
            proposed_insulin=50.0,
            sample=0,
            interval_minutes=5,
        )

        state_0 = wrapper.last_state

        # Die Mahlzeit wurde erkannt.
        self.assertEqual(
            len(state_0.meal_events),
            1,
        )

        # Das Mahlzeitenbudget ist positiv.
        self.assertGreater(
            state_0.meal_budget_remaining_U,
            0.0,
        )

        budget_before = state_0.meal_budget_remaining_U

        # BG liegt am Zielwert: keine Insulin-Mitigation.
        self.assertAlmostEqual(
            delivered_0,
            50.0,
        )

        # Die tatsächlich abgegebene Insulinrate
        # wird im IOB-Modell und Meal-Budget verbucht.
        wrapper.record_delivery(
            insulin_rate_mU_min=delivered_0,
            interval_minutes=5,
        )

        # --------------------------------------------------
        # Schritt 2: Fünf Minuten nach Mahlzeitenbeginn
        # --------------------------------------------------

        wrapper.observe_meals(current_time_min=5.0)

        wrapper.observe(
            bg_mg_dl=115.0,
            interval_minutes=5,
        )

        delivered_1 = wrapper.evaluate(
            proposed_insulin=basal,
            sample=5,
            interval_minutes=5,
        )

        state_1 = wrapper.last_state

        # Die Mahlzeit bleibt im Kontext vorhanden.
        self.assertEqual(
            len(state_1.meal_events),
            1,
        )

        # Glukose aus der Mahlzeit erscheint im Modell.
        self.assertGreater(
            state_1.glucose_appearance_mmol_min,
            0.0,
        )

        # Das Budget wurde durch die tatsächlich
        # abgegebene überbasale Insulinmenge reduziert.
        self.assertLess(
            state_1.meal_budget_remaining_U,
            budget_before,
        )

        # Erwarteter Budgetverbrauch:
        # (50 - Basalrate) mU/min * 5 min / 1000
        expected_consumption_U = (
            (delivered_0 - basal) * 5.0 / 1000.0
        )

        actual_consumption_U = (
            budget_before - state_1.meal_budget_remaining_U
        )

        self.assertAlmostEqual(
            actual_consumption_U,
            expected_consumption_U,
            places=6,
        )

        wrapper.record_delivery(
            insulin_rate_mU_min=delivered_1,
            interval_minutes=5,
        )

        # --------------------------------------------------
        # CSV-Protokollierung
        # --------------------------------------------------

        # Für beide Regelungsschritte wurde
        # genau ein CSV-Eintrag erzeugt.
        self.assertEqual(
            len(wrapper.csv_rows),
            2,
        )

        row_0 = wrapper.csv_rows[0]
        row_1 = wrapper.csv_rows[1]

        # Die Mahlzeit wurde protokolliert.
        self.assertEqual(
            row_0["meal_event_count"],
            1,
        )

        self.assertEqual(
            row_1["meal_event_count"],
            1,
        )

        # Der aktualisierte Meal-Kontext ist enthalten.
        self.assertAlmostEqual(
            row_1["glucose_appearance_mmol_min"],
            state_1.glucose_appearance_mmol_min,
        )

        self.assertAlmostEqual(
            row_1["meal_budget_remaining_U"],
            state_1.meal_budget_remaining_U,
        )

        # Beide tatsächlich abgegebenen Insulinraten
        # wurden korrekt in der CSV gespeichert.
        self.assertAlmostEqual(
            row_0["delivered_insulin_mU_min"],
            delivered_0,
        )

        self.assertAlmostEqual(
            row_1["delivered_insulin_mU_min"],
            delivered_1,
        )

        # Die Statistik zählt beide Bewertungen.
        self.assertEqual(
            wrapper.stats.calls,
            2,
        )


if __name__ == "__main__":
    unittest.main()
