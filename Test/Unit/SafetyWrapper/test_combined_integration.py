
import unittest

from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
)
from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules


class TestCombinedIntegration(unittest.TestCase):
    """
    Prüft die gemeinsame Verarbeitung von Mahlzeit,
    körperlicher Aktivität und Insulinabgabe.
    """

    def test_meal_and_activity_across_two_steps(self):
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
            heart_rate_signal=[120.0] * 40,
            HRrest=60.0,
            HRmax=160.0,
            sampling_time_min=1.0,
            start_time_min=0.0,
            intervention_enabled=True,
        )

        # Positiver IOB-Exzess als definierte Testbedingung.
        wrapper.S1 += 0.5

        # --------------------------------------------------
        # Erster Regelungsschritt: t = 9 Minuten
        # --------------------------------------------------

        wrapper.observe_meals(current_time_min=9.0)
        wrapper.observe_activity(current_time_min=9.0)

        wrapper.observe(bg_mg_dl=140.0)
        wrapper.observe(bg_mg_dl=138.0)

        delivered_1 = wrapper.evaluate(
            proposed_insulin=50.0,
            sample=9,
        )

        state_1 = wrapper.last_state

        self.assertEqual(
            state_1.activity_state,
            "ACTIVE",
        )

        self.assertEqual(len(state_1.meal_events), 1)

        self.assertGreater(
            state_1.glucose_appearance_mmol_min,
            0.0,
        )

        self.assertGreater(
            state_1.meal_budget_remaining_U,
            0.0,
        )

        self.assertEqual(
            wrapper.last_safety_state,
            CombinedSafetyRules.STATE_ACTIVITY_WARNING,
        )

        self.assertEqual(
            wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertAlmostEqual(delivered_1, basal)

        wrapper.record_delivery(
            insulin_rate_mU_min=delivered_1,
            interval_minutes=5,
        )

        # --------------------------------------------------
        # Zweiter Regelungsschritt: t = 14 Minuten
        # --------------------------------------------------

        wrapper.observe_meals(current_time_min=14.0)
        wrapper.observe_activity(current_time_min=14.0)

        wrapper.observe(bg_mg_dl=136.0)

        delivered_2 = wrapper.evaluate(
            proposed_insulin=50.0,
            sample=14,
        )

        state_2 = wrapper.last_state

        self.assertEqual(
            state_2.activity_state,
            "ACTIVE",
        )

        self.assertEqual(len(state_2.meal_events), 1)

        self.assertTrue(
            wrapper.safety_rules.assess_activity_risk(state_2)
        )

        self.assertEqual(
            wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertAlmostEqual(delivered_2, basal)

        wrapper.record_delivery(
            insulin_rate_mU_min=delivered_2,
            interval_minutes=5,
        )

        # --------------------------------------------------
        # Protokollierung
        # --------------------------------------------------

        self.assertEqual(len(wrapper.csv_rows), 2)

        self.assertAlmostEqual(
            wrapper.csv_rows[0]["delivered_insulin_mU_min"],
            delivered_1,
        )

        self.assertAlmostEqual(
            wrapper.csv_rows[1]["delivered_insulin_mU_min"],
            delivered_2,
        )

        self.assertEqual(wrapper.stats.calls, 2)


if __name__ == "__main__":
    unittest.main()
