
import unittest

from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
    WrapperState,
)


class TestCombinedSafety(unittest.TestCase):
    """Prüft Priorisierung und konkurrierende Safety-Risiken."""

    def setUp(self):
        self.basal = 1000.0 / 60.0

        self.wrapper = SimpleSafetyWrapper(
            patient_idx=0,
            tmaxI=60.0,
            basal_rate_U_hr=1.0,
            correction_factor=40.0,
            carb_insulin_ratio=10.0,
            target_bg_mg_dl=110.0,
            meal_events=[],
            AG=0.8,
            tmaxG=40.0,
            tmaxGFast=20.0,
            heart_rate_signal=[70.0] * 300,
            HRrest=60.0,
            HRmax=160.0,
            sampling_time_min=1.0,
            intervention_enabled=True,
        )

        self.rules = self.wrapper.safety_rules

    def make_state(
        self,
        bg=130.0,
        bg_rate=-0.3,
        iob_excess=1.0,
        diob_dt=0.0,
        proposed_insulin=50.0,
        activity_state="ACTIVE",
        meal_budget_exceeded=False,
        glucose_appearance=0.0,
        d_glucose_appearance_dt=0.0,
    ):
        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=diob_dt,
            proposed_insulin=proposed_insulin,
            proposed_excess=proposed_insulin - self.basal,
            activity_state=activity_state,
            heart_rate_bpm=120.0,
            hrr_relative=0.6,
            meal_budget_exceeded=meal_budget_exceeded,
            glucose_appearance_mmol_min=glucose_appearance,
            d_glucose_appearance_dt_mmol_min2=(
                d_glucose_appearance_dt
            ),
        )

    def test_critical_hypoglycemia_has_highest_priority(self):
        """Kritische Hypoglykämie überlagert andere Risiken."""

        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
            activity_state="ACTIVE",
            meal_budget_exceeded=True,
        )

        safety_state, assessment = self.rules.assess(state)

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        delivered = self.wrapper.mitigate(
            state, safety_state, assessment
        )

        self.assertEqual(delivered, 0.0)

    def test_accumulation_has_priority_over_activity(self):
        """
        Bei gleichzeitigem Akkumulations- und Activity-Risiko
        hat die Akkumulationswarnung Vorrang.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.02,
            activity_state="ACTIVE",
        )

        safety_state, assessment = self.rules.assess(state)

        self.assertTrue(
            self.rules.assess_activity_risk(state)
        )

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
        )

        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        delivered = self.wrapper.mitigate(
            state, safety_state, assessment
        )

        self.assertAlmostEqual(delivered, self.basal)

    def test_simultaneous_meal_and_activity_risk(self):
        """
        Activity-Risiko und Meal-Budget-Risiko liegen
        gleichzeitig vor.

        Zusätzliche Insulinabgabe muss begrenzt werden.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.0,
            activity_state="ACTIVE",
            meal_budget_exceeded=True,
        )

        self.assertTrue(
            self.rules.assess_activity_risk(state)
        )

        self.assertTrue(
            self.rules.assess_meal_budget_risk(state)
        )

        safety_state, assessment = self.rules.assess(state)

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_ACTIVITY_WARNING,
        )

        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        delivered = self.wrapper.mitigate(
            state, safety_state, assessment
        )

        self.assertAlmostEqual(delivered, self.basal)

    
    def test_meal_hyper_warning_without_activity_risk(self):
        """
        Bei ACTIVE und steigender mahlzeitenbedingter Glukose
        darf keine zusätzliche Insulinabgabe erzwungen werden.
        """
        state = self.make_state()
        state.bg = 150.0
        state.bg_rate = 0.3
        state.activity_state = "ACTIVE"
        state.iob_excess = 0.0
        state.diob_dt = 0.0
        state.proposed_insulin = 5.0
        state.proposed_excess = 5.0 - 1000.0 / 60.0
        state.glucose_appearance_mmol_min = 0.1
        state.d_glucose_appearance_dt_mmol_min2 = 0.01
        state.meal_budget_exceeded = False

        safety_state, assessment = self.rules.assess(state)

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_HYPER_WARNING_MEAL,
        )
        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_SAFE,
        )


    def test_recovery_without_meal_limits_insulin(self):
        """
        Ohne Mahlzeitenabsorption bleibt die bisherige
        aktivitätsbedingte Begrenzung während RECOVERY erhalten.
        """
        state = self.make_state()
        state.bg = 130.0
        state.bg_rate = -0.3
        state.activity_state = "RECOVERY"
        state.iob_excess = 1.0
        state.diob_dt = 0.0
        state.proposed_insulin = 50.0
        state.proposed_excess = 50.0 - 1000.0 / 60.0
        state.glucose_appearance_mmol_min = 0.0
        state.d_glucose_appearance_dt_mmol_min2 = 0.0
        state.meal_budget_exceeded = False

        safety_state, assessment = self.rules.assess(state)

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_ACTIVITY_RECOVERY_WARNING,
        )
        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )


    def test_recovery_with_meal_allows_mpc_request(self):
        """
        Bei RECOVERY und zunehmender Mahlzeitenabsorption
        wird die MPC-Anforderung nicht allein aufgrund
        des Aktivitätskontexts begrenzt.
        """
        state = self.make_state()
        state.bg = 130.0
        state.bg_rate = -0.3
        state.activity_state = "RECOVERY"
        state.iob_excess = 1.0
        state.diob_dt = 0.0
        state.proposed_insulin = 50.0
        state.proposed_excess = 50.0 - 1000.0 / 60.0
        state.glucose_appearance_mmol_min = 0.1
        state.d_glucose_appearance_dt_mmol_min2 = 0.01
        state.meal_budget_exceeded = False

        safety_state, assessment = self.rules.assess(state)

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_NORMAL,
        )
        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_SAFE,
        )


if __name__ == "__main__":
    unittest.main()
