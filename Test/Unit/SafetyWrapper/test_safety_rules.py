
import unittest

from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import WrapperState


class TestCombinedSafetyRules(unittest.TestCase):
    """
    Unit-Tests für die physiologische Zustandsklassifikation
    der Baseline-Safety-Regeln.

    Jeder Test verwendet einen definierten WrapperState.
    Es wird keine vollständige Simulation benötigt.
    """

    def setUp(self):
        """
        Erstellt vor jedem Test eine neue Instanz
        der Baseline-Safety-Regeln.
        """

        self.rules = CombinedSafetyRules(
            bg_target=110.0,
            correction_factor=40.0,
            basal_rate_U_hr=1.0,
        )

    def make_state(
        self,
        bg=110.0,
        bg_rate=0.0,
        iob_excess=0.0,
        diob_dt=0.0,
        proposed_insulin=20.0,
    ):
        """
        Erzeugt einen WrapperState mit Standardwerten.

        Einzelne Merkmale können für einen Test
        gezielt überschrieben werden.
        """

        basal_mU_min = 1000.0 / 60.0

        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=diob_dt,
            proposed_insulin=proposed_insulin,
            proposed_excess=proposed_insulin - basal_mU_min,
        )

    # --------------------------------------------------
    # BG-Klassifikation
    # --------------------------------------------------

    def test_bg_below_hypo_threshold(self):
        state = self.make_state(bg=69.99)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_level"], "LOW")

    def test_bg_exactly_at_hypo_threshold(self):
        state = self.make_state(bg=70.0)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_level"], "BELOW_TARGET")

    def test_bg_exactly_at_target(self):
        state = self.make_state(bg=110.0)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_level"], "TARGET")

    def test_bg_exactly_at_hyper_threshold(self):
        state = self.make_state(bg=180.0)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_level"], "ABOVE_TARGET")

    def test_bg_above_hyper_threshold(self):
        state = self.make_state(bg=180.01)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_level"], "HIGH")

    # --------------------------------------------------
    # Trend-Klassifikation
    # --------------------------------------------------

    def test_bg_trend_exactly_at_falling_threshold(self):
        state = self.make_state(bg_rate=-0.1)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_trend"], "STABLE")

    def test_bg_trend_below_falling_threshold(self):
        state = self.make_state(bg_rate=-0.11)

        features = self.rules.classify_features(state)

        self.assertEqual(features["bg_trend"], "FALLING")

    # --------------------------------------------------
    # Safety States
    # --------------------------------------------------

    def test_normal_state(self):
        state = self.make_state(
            bg=110.0,
            bg_rate=0.0,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_NORMAL,
        )

    def test_hypo_critical(self):
        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

    def test_hypo_recovering(self):
        state = self.make_state(
            bg=65.0,
            bg_rate=0.3,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPO_RECOVERING,
        )

    def test_hyper_critical(self):
        state = self.make_state(
            bg=200.0,
            bg_rate=0.3,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPER_CRITICAL,
        )

    def test_hyper_recovering(self):
        state = self.make_state(
            bg=200.0,
            bg_rate=-0.3,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPER_RECOVERING,
        )

    # --------------------------------------------------
    # Regelprioritäten
    # --------------------------------------------------

    def test_accumulating_warning_above_target(self):
        """
        Die Akkumulationswarnung darf nicht mehr
        auf BELOW_TARGET beschränkt sein.
        """

        state = self.make_state(
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
        )

    def test_critical_hypo_has_priority_over_accumulating(self):
        """
        Eine kritische Hypoglykämie muss Vorrang
        vor der Akkumulationswarnung haben.
        """

        state = self.make_state(
            bg=65.0,
            bg_rate=-0.3,
            iob_excess=1.0,
            diob_dt=0.01,
        )

        result = self.rules.assess_state(state)

        self.assertEqual(
            result,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )


if __name__ == "__main__":
    unittest.main()
