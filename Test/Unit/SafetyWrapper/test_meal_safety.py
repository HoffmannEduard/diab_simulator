
import unittest

from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
    WrapperState,
)


class TestMealSafety(unittest.TestCase):
    """
    Zentrale Unit- und Integrationstests für den Meal-Kontext.

    Prüft:
    - Erkennung von Mahlzeiten
    - Modellierte Glukoseaufnahme
    - Insulinbudget
    - Meal-spezifische Safety-Entscheidungen
    - Meal-spezifische Mitigation

    Die gemeinsamen Baseline-Funktionen werden hier
    nicht erneut getestet.
    """

    def setUp(self):
        self.basal = 1000.0 / 60.0

        self.rules = CombinedSafetyRules(
            bg_target=110.0,
            correction_factor=40.0,
            basal_rate_U_hr=1.0,
            max_insulin_rate_mU_min=120.0,
        )

    def make_wrapper(self, meal_events=None):
        """
        Erstellt einen Meal-Wrapper mit definierten
        physiologischen Testparametern.
        """

        if meal_events is None:
            meal_events = []

        return SimpleSafetyWrapper(
            patient_idx=0,
            tmaxI=60.0,
            basal_rate_U_hr=1.0,
            correction_factor=40.0,
            carb_insulin_ratio=10.0,
            target_bg_mg_dl=110.0,
            meal_events=meal_events,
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

    def make_state(
        self,
        bg=150.0,
        bg_rate=0.3,
        iob_excess=0.0,
        proposed_insulin=None,
        glucose_appearance=0.1,
        d_glucose_appearance_dt=0.01,
        meal_budget_exceeded=False,
    ):
        """Erstellt einen kontrollierten Meal-Safety-State."""

        if proposed_insulin is None:
            proposed_insulin = self.basal

        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=0.0,
            proposed_insulin=proposed_insulin,
            proposed_excess=proposed_insulin - self.basal,
            glucose_appearance_mmol_min=glucose_appearance,
            d_glucose_appearance_dt_mmol_min2=(
                d_glucose_appearance_dt
            ),
            meal_budget_exceeded=meal_budget_exceeded,
        )

    # --------------------------------------------------
    # 1. MealContext
    # --------------------------------------------------

    def test_no_meal_has_no_glucose_appearance(self):
        """Ohne Mahlzeit entsteht keine Glukoseaufnahme."""

        wrapper = self.make_wrapper(meal_events=[])

        wrapper.observe_meals(current_time_min=5.0)

        features = (
            wrapper.meal_context.get_absorption_features()
        )

        self.assertAlmostEqual(
            features["glucose_appearance_mmol_min"],
            0.0,
        )

        self.assertEqual(
            len(wrapper.meal_context.get_context()),
            0,
        )

    def test_meal_event_is_observed(self):
        """Eine Mahlzeit wird zum richtigen Zeitpunkt erkannt."""

        wrapper = self.make_wrapper(
            meal_events=[
                (0.0, 60.0, "Meal", 15.0),
            ]
        )

        wrapper.observe_meals(current_time_min=0.0)

        self.assertEqual(
            len(wrapper.meal_context.get_context()),
            1,
        )

    def test_meal_produces_glucose_appearance(self):
        """Nach einer Mahlzeit wird Glukoseaufnahme modelliert."""

        wrapper = self.make_wrapper(
            meal_events=[
                (0.0, 60.0, "Meal", 15.0),
            ]
        )

        wrapper.observe_meals(current_time_min=0.0)
        wrapper.observe_meals(current_time_min=5.0)

        features = (
            wrapper.meal_context.get_absorption_features()
        )

        self.assertGreater(
            features["glucose_appearance_mmol_min"],
            0.0,
        )

    # --------------------------------------------------
    # 2. MealInsulinBudget
    # --------------------------------------------------

    def test_meal_creates_insulin_budget(self):
        """
        Eine registrierte Mahlzeit erzeugt ein
        positives zusätzliches Insulinbudget.
        """

        wrapper = self.make_wrapper(
            meal_events=[
                (0.0, 60.0, "Meal", 15.0),
            ]
        )

        wrapper.observe_meals(current_time_min=0.0)

        state = wrapper.build_state(
            bg=110.0,
            bg_rate=0.0,
            proposed_insulin=self.basal,
        )

        self.assertGreater(
            state.meal_budget_remaining_U,
            0.0,
        )

    def test_actual_extra_insulin_reduces_meal_budget(self):
        """
        Tatsächlich abgegebenes zusätzliches Insulin
        muss vom verfügbaren Meal-Budget abgezogen werden.
        """

        wrapper = self.make_wrapper(
            meal_events=[
                (0.0, 60.0, "Meal", 15.0),
            ]
        )

        wrapper.observe_meals(current_time_min=0.0)

        before = wrapper.meal_budget.snapshot(
            now_min=0.0,
            proposed_rate_mU_min=self.basal,
            basal_rate_mU_min=self.basal,
            dt_min=5.0,
        )

        # Tatsächlich abgegebene Rate über Basalniveau
        wrapper.record_delivery(
            insulin_rate_mU_min=50.0,
            interval_minutes=5,
        )

        after = wrapper.meal_budget.snapshot(
            now_min=0.0,
            proposed_rate_mU_min=self.basal,
            basal_rate_mU_min=self.basal,
            dt_min=5.0,
        )

        self.assertLess(
            after["meal_budget_remaining_U"],
            before["meal_budget_remaining_U"],
        )

    # --------------------------------------------------
    # 3. Meal-spezifische Safety States
    # --------------------------------------------------

    def test_rising_meal_absorption_triggers_meal_warning(self):
        """
        Bei steigendem BG und zunehmender
        Glukoseaufnahme entsteht HYPER_WARNING_MEAL.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            glucose_appearance=0.1,
            d_glucose_appearance_dt=0.01,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPER_WARNING_MEAL,
        )

    def test_no_rising_absorption_does_not_trigger_meal_warning(self):
        """
        Ohne zunehmende Glukoseaufnahme darf
        HYPER_WARNING_MEAL nicht ausgelöst werden.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            glucose_appearance=0.1,
            d_glucose_appearance_dt=0.0,
        )

        result = self.rules.assess_state(state)

        self.assertNotEqual(
            result,
            CombinedSafetyRules.STATE_HYPER_WARNING_MEAL,
        )

    # --------------------------------------------------
    # 4. Meal-spezifisches Action Assessment
    #    und Mitigation
    # --------------------------------------------------

    def test_meal_warning_corrects_underbasal_insulin(self):
        """
        Eine unterbasale Insulinrate wird bei
        HYPER_WARNING_MEAL als unsicher bewertet.

        Der Wrapper berechnet daraufhin eine
        IOB-begrenzte Hyperkorrektur.
        """

        wrapper = self.make_wrapper()

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            iob_excess=0.0,
            proposed_insulin=5.0,
            glucose_appearance=0.1,
            d_glucose_appearance_dt=0.01,
        )

        safety_state, assessment = (
            wrapper.safety_rules.assess(state)
        )

        self.assertEqual(
            safety_state,
            CombinedSafetyRules.STATE_HYPER_WARNING_MEAL,
        )

        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
        )

        delivered = wrapper.mitigate(
            state=state,
            safety_state=safety_state,
            action_assessment=assessment,
        )

        # (150 - 110) / 40 = 1 U Korrekturbedarf.
        # 1 U über tmaxI = 60 min entspricht
        # 1000 / 60 mU/min zusätzlicher Insulinrate.
        expected = self.basal + 1000.0 / 60.0

        self.assertAlmostEqual(
            delivered,
            expected,
        )

    def test_budget_risk_limits_extra_insulin_to_basal(self):
        """
        Bei überschrittenem Meal-Budget, fallendem BG
        und positivem IOB-Exzess wird zusätzliche
        Insulinabgabe auf basal begrenzt.
        """

        wrapper = self.make_wrapper()

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            proposed_insulin=50.0,
            glucose_appearance=0.1,
            d_glucose_appearance_dt=0.0,
            meal_budget_exceeded=True,
        )

        self.assertTrue(
            wrapper.safety_rules.assess_meal_budget_risk(state)
        )

        safety_state, assessment = (
            wrapper.safety_rules.assess(state)
        )

        self.assertEqual(
            assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        delivered = wrapper.mitigate(
            state=state,
            safety_state=safety_state,
            action_assessment=assessment,
        )

        self.assertAlmostEqual(
            delivered,
            self.basal,
        )


if __name__ == "__main__":
    unittest.main()
