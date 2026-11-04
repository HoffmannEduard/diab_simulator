
import unittest

from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
    WrapperState,
)


class TestBaselineMitigation(unittest.TestCase):
    """
    Unit-Tests für die Insulin-Mitigation der Baseline.

    Prüft die freigegebene Insulinrate bei verschiedenen
    Safety States und Action Assessments.

    Es wird keine vollständige Simulation benötigt.
    """

    def setUp(self):
        """
        Erstellt für jeden Test einen neuen Safety Wrapper
        mit definierten Patientenparametern.
        """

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
            start_time_min=0.0,
            intervention_enabled=True,
        )

        self.basal = 1000.0 / 60.0
        self.maximum = self.wrapper.max_insulin_rate_mU_min

    def make_state(
        self,
        bg=110.0,
        bg_rate=0.0,
        iob_excess=0.0,
        diob_dt=0.0,
        proposed_insulin=None,
    ):
        """Erstellt einen definierten WrapperState."""

        if proposed_insulin is None:
            proposed_insulin = self.basal

        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=diob_dt,
            proposed_insulin=proposed_insulin,
            proposed_excess=proposed_insulin - self.basal,
        )

    def assess_and_mitigate(self, state):
        """
        Bewertet einen State und berechnet bei einer
        unsicheren Aktion die resultierende Insulinrate.

        Dieser Testpfad überprüft die Kombination aus
        SafetyRules und der Mitigationsfunktion.
        """

        safety_state, action_assessment = (
            self.wrapper.safety_rules.assess(state)
        )

        if action_assessment == CombinedSafetyRules.ACTION_SAFE:
            return state.proposed_insulin

        return self.wrapper.mitigate(
            state=state,
            safety_state=safety_state,
            action_assessment=action_assessment,
        )

    # --------------------------------------------------
    # Sichere Insulinaktionen
    # --------------------------------------------------

    def test_normal_action_remains_unchanged(self):
        """Eine sichere Insulinanforderung bleibt unverändert."""

        state = self.make_state(
            bg=110.0,
            proposed_insulin=50.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, 50.0)

    def test_basal_rate_remains_unchanged(self):
        """Die sichere Basalrate bleibt unverändert."""

        state = self.make_state(
            bg=110.0,
            proposed_insulin=self.basal,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.basal)

    # --------------------------------------------------
    # Kritische Hypoglykämie
    # --------------------------------------------------

    def test_hypo_critical_stops_insulin(self):
        """Bei HYPO_CRITICAL wird die Insulinabgabe gestoppt."""

        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
            proposed_insulin=50.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, 0.0)

    def test_hypo_recovering_stops_insulin(self):
        """
        Auch bei HYPO_RECOVERING bleibt die
        Insulinabgabe zunächst gestoppt.
        """

        state = self.make_state(
            bg=65.0,
            bg_rate=0.3,
            proposed_insulin=50.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, 0.0)

    # --------------------------------------------------
    # Hypoglykämie-Warnungen
    # --------------------------------------------------

    def test_hypo_warning_limits_to_basal(self):
        """
        Eine überbasale Anforderung wird bei einer
        prädiktiven Hypoglykämiewarnung auf basal begrenzt.
        """

        state = self.make_state(
            bg=85.0,
            bg_rate=-0.3,
            proposed_insulin=50.0,
        )

        self.assertEqual(
            self.wrapper.safety_rules.assess_state(state),
            CombinedSafetyRules.STATE_HYPO_WARNING,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.basal)

    def test_accumulating_limits_to_basal(self):
        """
        Bei fallendem BG und steigendem IOB wird
        zusätzliches Insulin auf basal begrenzt.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
            proposed_insulin=50.0,
        )

        self.assertEqual(
            self.wrapper.safety_rules.assess_state(state),
            CombinedSafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.basal)

    def test_accumulating_does_not_raise_underbasal_insulin(self):
        """
        Bei einer Akkumulationswarnung wird eine
        bereits unterbasale Rate nicht angehoben.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
            proposed_insulin=5.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, 5.0)

    # --------------------------------------------------
    # Technische Maximalrate
    # --------------------------------------------------

    def test_technical_overdelivery_is_limited(self):
        """
        Eine technisch zu hohe Insulinrate wird
        auf die konfigurierte Maximalrate begrenzt.
        """

        state = self.make_state(
            bg=110.0,
            proposed_insulin=150.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.maximum)

    # --------------------------------------------------
    # Hyperglykämie
    # --------------------------------------------------

    def test_hyper_warning_raises_underbasal_to_basal(self):
        """
        Bei HYPER_WARNING wird eine unterbasale
        Insulinanforderung bis zur Basalrate angehoben.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            iob_excess=-0.5,
            proposed_insulin=5.0,
        )

        self.assertEqual(
            self.wrapper.safety_rules.assess_state(state),
            CombinedSafetyRules.STATE_HYPER_WARNING,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.basal)

    def test_hyper_critical_uses_correction_budget(self):
        """
        Bei kritischer Hyperglykämie wird eine
        IOB-begrenzte Hyperkorrektur berechnet.
        """

        state = self.make_state(
            bg=220.0,
            bg_rate=0.3,
            iob_excess=0.5,
            proposed_insulin=5.0,
        )

        self.assertEqual(
            self.wrapper.safety_rules.assess_state(state),
            CombinedSafetyRules.STATE_HYPER_CRITICAL,
        )

        # Korrekturbedarf:
        # (220 - 110) / 40 = 2.75 U
        # 2.75 - 0.5 U IOB-Exzess = 2.25 U
        # 2.25 * 1000 / 60 = 37.5 mU/min
        # plus 16.666... mU/min Basalrate
        expected = self.basal + 37.5

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, expected)

    def test_hyper_correction_respects_maximum(self):
        """
        Die Hyperkorrektur darf die technische
        Maximalrate nicht überschreiten.
        """

        state = self.make_state(
            bg=400.0,
            bg_rate=0.5,
            iob_excess=0.0,
            proposed_insulin=5.0,
        )

        result = self.assess_and_mitigate(state)

        self.assertAlmostEqual(result, self.maximum)

    # --------------------------------------------------
    # Integration über evaluate()
    # --------------------------------------------------

    def test_evaluate_applies_mitigation_when_enabled(self):
        """
        Der aktive Wrapper muss eine erkannte
        kritische Hypoglykämie tatsächlich mitigieren.
        """

        self.wrapper.observe(
            bg_mg_dl=65.0,
            interval_minutes=5,
        )

        result = self.wrapper.evaluate(
            proposed_insulin=50.0,
            sample=0,
            interval_minutes=5,
        )

        self.assertAlmostEqual(result, 0.0)

        self.assertEqual(
            self.wrapper.last_safety_state,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

        self.assertEqual(
            self.wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertEqual(self.wrapper.stats.mitigation_count, 1)

        self.assertTrue(
            self.wrapper.csv_rows[-1]["mitigation_applied"]
        )

    def test_evaluate_does_not_mitigate_when_disabled(self):
        """
        Bei deaktivierter Mitigation muss die
        MPC-Anforderung unverändert bleiben.

        Die unsichere Aktion wird trotzdem erkannt.
        """

        self.wrapper.intervention_enabled = False

        self.wrapper.observe(
            bg_mg_dl=65.0,
            interval_minutes=5,
        )

        result = self.wrapper.evaluate(
            proposed_insulin=50.0,
            sample=0,
            interval_minutes=5,
        )

        self.assertAlmostEqual(result, 50.0)

        self.assertEqual(
            self.wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertEqual(self.wrapper.stats.mitigation_count, 0)

        self.assertFalse(
            self.wrapper.csv_rows[-1]["mitigation_applied"]
        )


if __name__ == "__main__":
    unittest.main()
