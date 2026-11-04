
import unittest
import math

from pymgipsim.Controllers.HCL0.SafetyRules import ActivitySafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import WrapperState


class TestBaselineActionAssessment(unittest.TestCase):
    """
    Unit-Tests für die Bewertung vorgeschlagener Insulinaktionen.

    Prüft SAFE_ACTION, UNSAFE_OVERDELIVERY und
    UNSAFE_UNDERDELIVERY unter definierten Bedingungen.

    Es wird keine Mitigation und keine Simulation ausgeführt.
    """

    def setUp(self):
        """
        Erstellt vor jedem Test eine neue Instanz
        der Baseline-Safety-Regeln.
        """

        self.basal_mU_min = 1000.0 / 60.0
        self.max_insulin_mU_min = 120.0

        self.rules = ActivitySafetyRules(
            bg_target=110.0,
            correction_factor=40.0,
            basal_rate_U_hr=1.0,
            max_insulin_rate_mU_min=self.max_insulin_mU_min,
        )

    def make_state(
        self,
        bg=110.0,
        bg_rate=0.0,
        iob_excess=0.0,
        diob_dt=0.0,
        proposed_insulin=None,
    ):
        """
        Erstellt einen definierten WrapperState.

        proposed_excess wird konsistent aus der
        vorgeschlagenen Rate und der Basalrate berechnet.
        """

        if proposed_insulin is None:
            proposed_insulin = self.basal_mU_min

        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=diob_dt,
            proposed_insulin=proposed_insulin,
            proposed_excess=(
                proposed_insulin - self.basal_mU_min
            ),
        )

    def assess_action(self, state):
        """
        Bestimmt zunächst den Safety State und bewertet
        anschließend die vorgeschlagene Insulinrate.
        """

        safety_state = self.rules.assess_state(state)

        return self.rules.assess_action(
            state=state,
            safety_state=safety_state,
        )

    # --------------------------------------------------
    # Sichere Insulinaktionen
    # --------------------------------------------------

    def test_basal_insulin_is_safe_in_normal_state(self):
        """Eine Basalrate ist im NORMAL-State zulässig."""

        state = self.make_state(
            bg=110.0,
            proposed_insulin=self.basal_mU_min,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    def test_overbasal_insulin_is_safe_in_normal_state(self):
        """
        Eine technisch zulässige überbasale Insulinrate
        ist ohne weitere Risikobedingungen erlaubt.
        """

        state = self.make_state(
            bg=110.0,
            proposed_insulin=50.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    def test_insulin_at_maximum_rate_is_safe(self):
        """
        Die technische Maximalrate selbst
        ist noch zulässig.
        """

        state = self.make_state(
            bg=110.0,
            proposed_insulin=self.max_insulin_mU_min,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    # --------------------------------------------------
    # Technisch unzulässige Insulinaktionen
    # --------------------------------------------------

    def test_negative_insulin_is_unsafe(self):
        """Eine negative Insulinrate ist technisch unzulässig."""

        state = self.make_state(
            proposed_insulin=-1.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

    def test_insulin_above_maximum_is_unsafe(self):
        """
        Eine Anforderung oberhalb der technischen
        Maximalrate muss erkannt werden.
        """

        state = self.make_state(
            proposed_insulin=121.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

    def test_nan_insulin_is_unsafe(self):
        """Eine nicht endliche Insulinrate ist unzulässig."""

        state = self.make_state(
            proposed_insulin=math.nan,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

    # --------------------------------------------------
    # Kritische Hypoglykämie
    # --------------------------------------------------

    def test_insulin_during_critical_hypo_is_unsafe(self):
        """
        Eine positive Insulinrate während einer
        kritischen Hypoglykämie ist unsicher.
        """

        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
            proposed_insulin=self.basal_mU_min,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

    def test_zero_insulin_during_critical_hypo_is_safe(self):
        """
        Ein Insulinstopp während einer kritischen
        Hypoglykämie ist zulässig.
        """

        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
            proposed_insulin=0.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    # --------------------------------------------------
    # Hypoglykämie-Warnungen
    # --------------------------------------------------

    def test_overbasal_insulin_during_accumulating_is_unsafe(self):
        """
        Bei fallendem BG, positivem IOB-Exzess und
        steigendem IOB ist zusätzliches Insulin unsicher.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
            proposed_insulin=50.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            ActivitySafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

    def test_basal_insulin_during_accumulating_is_safe(self):
        """
        Die Akkumulationswarnung verbietet nur
        zusätzliche Insulinabgabe über Basal.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
            proposed_insulin=self.basal_mU_min,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    # --------------------------------------------------
    # Hyperglykämie-Warnung
    # --------------------------------------------------

    def test_underbasal_insulin_during_hyper_warning_is_unsafe(self):
        """
        Bei steigender Glukose oberhalb des Zielwerts
        und fehlendem positiven IOB-Exzess ist eine
        unterbasale Insulinanforderung unsicher.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            iob_excess=-0.5,
            proposed_insulin=5.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            ActivitySafetyRules.STATE_HYPER_WARNING,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
        )

    def test_basal_insulin_during_hyper_warning_is_safe(self):
        """
        Eine Basalrate während HYPER_WARNING
        wird nicht als Unterdosierung bewertet.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            iob_excess=-0.5,
            proposed_insulin=self.basal_mU_min,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    # --------------------------------------------------
    # Kritische Hyperglykämie
    # --------------------------------------------------

    def test_underbasal_insulin_with_correction_budget_is_unsafe(self):
        """
        Kritische Hyperglykämie mit steigendem BG
        und verbleibendem Korrekturbudget.
        """

        state = self.make_state(
            bg=220.0,
            bg_rate=0.3,
            iob_excess=0.5,
            proposed_insulin=5.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            ActivitySafetyRules.STATE_HYPER_CRITICAL,
        )

        self.assertGreater(
            self.rules.calculate_correction_budget(state),
            0.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
        )

    def test_underbasal_insulin_without_correction_budget_is_safe(self):
        """
        Ist das Korrekturbudget bereits ausgeschöpft,
        löst die unterbasale Rate in HYPER_CRITICAL
        keine zusätzliche Unterdosierungsbewertung aus.
        """

        state = self.make_state(
            bg=220.0,
            bg_rate=0.3,
            iob_excess=5.0,
            proposed_insulin=5.0,
        )

        self.assertEqual(
            self.rules.calculate_correction_budget(state),
            0.0,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_SAFE,
        )

    # --------------------------------------------------
    # Regelpriorität
    # --------------------------------------------------

    def test_technical_limit_has_priority_over_hyper_warning(self):
        """
        Eine technisch unzulässige Insulinanforderung
        muss auch bei Hyperglykämie erkannt werden.
        """

        state = self.make_state(
            bg=150.0,
            bg_rate=0.3,
            iob_excess=-0.5,
            proposed_insulin=150.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            ActivitySafetyRules.STATE_HYPER_WARNING,
        )

        result = self.assess_action(state)

        self.assertEqual(
            result,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )


if __name__ == "__main__":
    unittest.main()
