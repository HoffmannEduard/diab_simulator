
import unittest

from pymgipsim.Controllers.HCL0.ActivityContext import ActivityContext
from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import (
    SimpleSafetyWrapper,
    WrapperState,
)


class TestActivitySafety(unittest.TestCase):
    """
    Zentrale Tests für den Activity-Safety-Wrapper.

    Prüft:
    - Aktivitätserkennung
    - Mindestdauer und Recovery-Fenster
    - Zeitliche Verarbeitung ohne Look-ahead
    - Activity-spezifische Safety States
    - Action Assessment und Mitigation
    - Integration mit CSV und Insulindepot

    Die gemeinsamen Baseline-Regeln werden nicht
    erneut umfassend getestet.
    """

    def setUp(self):
        self.basal = 1000.0 / 60.0

        self.rules = CombinedSafetyRules(
            bg_target=110.0,
            correction_factor=40.0,
            basal_rate_U_hr=1.0,
            max_insulin_rate_mU_min=120.0,
        )

    def make_context(self, heart_rate_signal):
        """Erstellt einen Aktivitätskontext mit festen Parametern."""

        return ActivityContext(
            heart_rate_signal=heart_rate_signal,
            HRrest=60.0,
            HRmax=160.0,
            sampling_time_min=1.0,
            start_time_min=0.0,
        )

    def make_state(
        self,
        activity_state="INACTIVE",
        bg=130.0,
        bg_rate=-0.3,
        iob_excess=1.0,
        proposed_insulin=50.0,
    ):
        """Erstellt einen definierten WrapperState."""

        return WrapperState(
            bg=bg,
            bg_rate=bg_rate,
            iob=2.0 + iob_excess,
            iob_excess=iob_excess,
            diob_dt=0.0,
            proposed_insulin=proposed_insulin,
            proposed_excess=proposed_insulin - self.basal,
            activity_state=activity_state,
            heart_rate_bpm=120.0,
            hrr_relative=0.6,
        )

    # --------------------------------------------------
    # 1. ActivityContext
    # --------------------------------------------------

    def test_resting_heart_rate_remains_inactive(self):
        """Eine normale Ruheherzfrequenz löst keine Aktivität aus."""

        context = self.make_context(
            heart_rate_signal=[70.0] * 100
        )

        context.observe_activity(current_time_min=20.0)

        features = context.get_features()

        self.assertEqual(
            features["activity_state"],
            ActivityContext.INACTIVE,
        )

        self.assertAlmostEqual(
            features["hrr_relative"],
            0.1,
        )

    def test_activity_requires_minimum_duration(self):
        """
        Die Aktivitätsschwelle muss mindestens
        zehn Minuten erreicht sein.

        Bei einem Minutenraster entsprechen die
        Werte t=0 bis t=9 zehn Messintervallen.
        """

        context = self.make_context(
            heart_rate_signal=[120.0] * 30
        )

        context.observe_activity(current_time_min=8.0)

        self.assertEqual(
            context.state,
            ActivityContext.INACTIVE,
        )

        context.observe_activity(current_time_min=9.0)

        self.assertEqual(
            context.state,
            ActivityContext.ACTIVE,
        )

        self.assertAlmostEqual(
            context.hrr_relative,
            0.6,
        )

    def test_recovery_starts_and_expires(self):
        """
        Nach dem Ende einer erkannten Aktivität
        beginnt die Recovery-Phase.

        Nach 60 Minuten ohne erneute Aktivität
        endet diese Phase.
        """

        context = self.make_context(
            heart_rate_signal=(
                [120.0] * 10
                + [70.0] * 100
            )
        )

        context.observe_activity(current_time_min=9.0)

        self.assertEqual(
            context.state,
            ActivityContext.ACTIVE,
        )

        # Bei t=10 fällt die Herzfrequenz.
        context.observe_activity(current_time_min=10.0)

        self.assertEqual(
            context.state,
            ActivityContext.RECOVERY,
        )

        self.assertAlmostEqual(
            context.get_features()[
                "minutes_since_activity_end"
            ],
            0.0,
        )

        # 59 Minuten nach Aktivitätsende
        context.observe_activity(current_time_min=69.0)

        self.assertEqual(
            context.state,
            ActivityContext.RECOVERY,
        )

        # 60 Minuten nach Aktivitätsende
        context.observe_activity(current_time_min=70.0)

        self.assertEqual(
            context.state,
            ActivityContext.INACTIVE,
        )

        self.assertIsNone(
            context.get_features()[
                "minutes_since_activity_end"
            ]
        )

    def test_observation_does_not_use_future_or_duplicate_data(self):
        """
        ActivityContext darf keine zukünftigen
        HR-Werte verwenden.

        Ein wiederholter Aufruf zum selben Zeitpunkt
        darf die Aktivitätsdauer nicht doppelt zählen.
        """

        context = self.make_context(
            heart_rate_signal=[120.0] * 30
        )

        context.observe_activity(current_time_min=4.0)

        self.assertAlmostEqual(
            context.elevated_duration_min,
            5.0,
        )

        self.assertEqual(
            context.state,
            ActivityContext.INACTIVE,
        )

        # Derselbe Zeitpunkt darf nicht erneut zählen.
        context.observe_activity(current_time_min=4.0)

        self.assertAlmostEqual(
            context.elevated_duration_min,
            5.0,
        )

        # Erst nach weiteren fünf HR-Messwerten aktiv.
        context.observe_activity(current_time_min=9.0)

        self.assertEqual(
            context.state,
            ActivityContext.ACTIVE,
        )

    def test_backward_observation_is_rejected(self):
        """Eine rückwärts gerichtete Aktualisierung ist unzulässig."""

        context = self.make_context(
            heart_rate_signal=[70.0] * 30
        )

        context.observe_activity(current_time_min=10.0)

        with self.assertRaises(ValueError):
            context.observe_activity(
                current_time_min=5.0
            )

    # --------------------------------------------------
    # 2. CombinedSafetyRules
    # --------------------------------------------------

    def test_active_risk_triggers_activity_warning(self):
        """
        ACTIVE + fallender BG + positiver IOB-Exzess
        löst ACTIVITY_WARNING aus.
        """

        state = self.make_state(
            activity_state="ACTIVE",
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            CombinedSafetyRules.STATE_ACTIVITY_WARNING,
        )

    def test_recovery_risk_triggers_recovery_warning(self):
        """
        RECOVERY + fallender BG + positiver IOB-Exzess
        löst ACTIVITY_RECOVERY_WARNING aus.
        """

        state = self.make_state(
            activity_state="RECOVERY",
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=1.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            CombinedSafetyRules.STATE_ACTIVITY_RECOVERY_WARNING,
        )

    def test_activity_without_iob_excess_is_not_activity_risk(self):
        """
        Aktivität allein genügt nicht:
        Ohne positiven IOB-Exzess darf keine
        aktivitätsbedingte Warnung entstehen.
        """

        state = self.make_state(
            activity_state="ACTIVE",
            bg=130.0,
            bg_rate=-0.3,
            iob_excess=0.0,
        )

        self.assertFalse(
            self.rules.assess_activity_risk(state)
        )

        self.assertEqual(
            self.rules.assess_state(state),
            CombinedSafetyRules.STATE_NORMAL,
        )

    def test_critical_hypoglycemia_has_priority(self):
        """
        Kritische Hypoglykämie hat Vorrang
        vor der Activity-Warnung.
        """

        state = self.make_state(
            activity_state="ACTIVE",
            bg=65.0,
            bg_rate=-0.3,
            iob_excess=1.0,
        )

        self.assertEqual(
            self.rules.assess_state(state),
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

    # --------------------------------------------------
    # 3. Vollständige Activity-Mitigation
    # --------------------------------------------------

    def test_active_risk_limits_insulin_and_records_delivery(self):
        """
        Ein vollständiger Regelungsschritt:

        1. Aktivität aus HR-Signal erkennen.
        2. Fallenden BG erfassen.
        3. Positiven IOB-Exzess berücksichtigen.
        4. Überbasale Insulinanforderung bewerten.
        5. Mitigation auf Basalrate anwenden.
        6. Tatsächliche Insulinabgabe protokollieren.
        """

        wrapper = SimpleSafetyWrapper(
            patient_idx=0,
            tmaxI=60.0,
            basal_rate_U_hr=1.0,
            correction_factor=40.0,
            target_bg_mg_dl=110.0,
            intervention_enabled=True,
            heart_rate_signal=[120.0] * 30,
            HRrest=60.0,
            HRmax=160.0,
            sampling_time_min=1.0,
            start_time_min=0.0,
            carb_insulin_ratio=10.0,
            meal_events=[],
            AG=0.8,
            tmaxG=40.0,
            tmaxGFast=20.0,
        )

        # Zehn erhöhte HR-Messwerte bis t=9:
        # Damit wird ACTIVE erreicht.
        wrapper.observe_activity(
            current_time_min=9.0
        )

        self.assertEqual(
            wrapper.activity_context.state,
            ActivityContext.ACTIVE,
        )

        # Definierter positiver IOB-Exzess von 0,5 U
        # für die kontrollierte Testkonstellation.
        wrapper.S1 += 0.5

        # Zwei CGM-Messungen mit fallendem BG.
        wrapper.observe(
            bg_mg_dl=140.0,
            interval_minutes=5,
        )

        wrapper.observe(
            bg_mg_dl=138.0,
            interval_minutes=5,
        )

        delivered = wrapper.evaluate(
            proposed_insulin=50.0,
            sample=9,
            interval_minutes=5,
        )

        self.assertEqual(
            wrapper.last_state.activity_state,
            ActivityContext.ACTIVE,
        )

        self.assertEqual(
            wrapper.last_safety_state,
            CombinedSafetyRules.STATE_ACTIVITY_WARNING,
        )

        self.assertEqual(
            wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        # Die überbasale Insulinrate wird begrenzt.
        self.assertAlmostEqual(
            delivered,
            self.basal,
        )

        wrapper.record_delivery(
            insulin_rate_mU_min=delivered,
            interval_minutes=5,
        )

        self.assertAlmostEqual(
            wrapper.csv_rows[-1][
                "delivered_insulin_mU_min"
            ],
            self.basal,
        )

        self.assertEqual(
            wrapper.stats.mitigation_count,
            1,
        )


if __name__ == "__main__":
    unittest.main()
