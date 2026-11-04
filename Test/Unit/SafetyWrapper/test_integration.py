
import math
import unittest

from pymgipsim.Controllers.HCL0.SafetyRules import CombinedSafetyRules
from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import SimpleSafetyWrapper


class TestBaselineIntegration(unittest.TestCase):
    """
    Integrationstests für die vollständige Verarbeitungskette
    des Baseline-Safety-Wrappers.

    Prüft die Zusammenarbeit von Beobachtung, Safety-Bewertung,
    Mitigation, Insulindepot und Statistik.

    Keine vollständige mGIPsim-Simulation erforderlich.
    """

    def setUp(self):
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

    def run_step(self, bg, proposed_insulin, sample):
        """
        Führt einen vollständigen Regelungsschritt aus.

        Die tatsächlich freigegebene Insulinrate wird
        anschließend im IOB-Modell verbucht.
        """

        self.wrapper.observe(
            bg_mg_dl=bg,
            interval_minutes=5,
        )

        delivered_insulin = self.wrapper.evaluate(
            proposed_insulin=proposed_insulin,
            sample=sample,
            interval_minutes=5,
        )

        self.wrapper.record_delivery(
            insulin_rate_mU_min=delivered_insulin,
            interval_minutes=5,
        )

        return delivered_insulin

    # --------------------------------------------------
    # 1. Hypoglykämie und IOB-Rückführung
    # --------------------------------------------------

    def test_hypoglycemia_stops_insulin_and_updates_iob(self):
        """
        Kritische Hypoglykämie führt zum Insulinstopp.

        Das Insulindepot muss anschließend mit der
        tatsächlich abgegebenen Rate fortgeschrieben werden.
        """

        delivered = self.run_step(
            bg=65.0,
            proposed_insulin=50.0,
            sample=0,
        )

        self.assertEqual(
            self.wrapper.last_safety_state,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

        self.assertEqual(
            self.wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertAlmostEqual(delivered, 0.0)

        # Analytische Referenz nach 5 Minuten ohne Insulin
        x = 5.0 / 60.0
        a = math.exp(-x)

        expected_iob = a + a * (1.0 + x)

        self.assertAlmostEqual(
            self.wrapper.estimate_iob(),
            expected_iob,
            places=10,
        )

        self.assertEqual(self.wrapper.stats.mitigation_count, 1)

        self.assertAlmostEqual(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"],
            0.0,
        )

    # --------------------------------------------------
    # 2. Mehrere Regelungsschritte
    # --------------------------------------------------

    def test_consecutive_steps_update_context_and_statistics(self):
        """
        Mehrere Regelungsschritte müssen BG-Trend,
        IOB, Safety State und Statistik konsistent aktualisieren.
        """

        # Schritt 1: normaler BG und basale Insulinabgabe
        delivered_0 = self.run_step(
            bg=110.0,
            proposed_insulin=self.basal,
            sample=0,
        )

        self.assertAlmostEqual(delivered_0, self.basal)

        self.assertEqual(
            self.wrapper.last_safety_state,
            CombinedSafetyRules.STATE_NORMAL,
        )

        initial_iob = self.wrapper.estimate_iob()

        # Schritt 2: deutlicher BG-Abfall
        delivered_1 = self.run_step(
            bg=100.0,
            proposed_insulin=50.0,
            sample=5,
        )

        # BG-Trend: (100 - 110) / 5 = -2 mg/dL/min
        self.assertAlmostEqual(
            self.wrapper.current_bg_rate,
            -2.0,
        )

        self.assertEqual(
            self.wrapper.last_safety_state,
            CombinedSafetyRules.STATE_HYPO_WARNING,
        )

        self.assertAlmostEqual(
            delivered_1,
            self.basal,
        )

        # Beide Schritte haben nur die Basalrate abgegeben.
        # Das Depot muss im basalen Gleichgewicht bleiben.
        self.assertAlmostEqual(
            self.wrapper.estimate_iob(),
            initial_iob,
            places=10,
        )

        # Zwei vollständige Bewertungen und CSV-Einträge
        self.assertEqual(self.wrapper.stats.calls, 2)
        self.assertEqual(len(self.wrapper.csv_rows), 2)
        self.assertEqual(self.wrapper.stats.mitigation_count, 1)

        # Tatsächlich abgegebene Rate in der letzten CSV-Zeile
        self.assertAlmostEqual(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"],
            self.basal,
        )

    # --------------------------------------------------
    # 3. Monitoring ohne Mitigation
    # --------------------------------------------------

    def test_disabled_mitigation_preserves_insulin_delivery(self):
        """
        Ohne aktive Mitigation bleibt die Controlleranforderung
        bestehen, obwohl sie als unsicher erkannt wird.
        """

        self.wrapper.intervention_enabled = False

        delivered = self.run_step(
            bg=65.0,
            proposed_insulin=50.0,
            sample=0,
        )

        self.assertEqual(
            self.wrapper.last_safety_state,
            CombinedSafetyRules.STATE_HYPO_CRITICAL,
        )

        self.assertEqual(
            self.wrapper.last_action_assessment,
            CombinedSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
        )

        self.assertAlmostEqual(delivered, 50.0)

        self.assertEqual(self.wrapper.stats.mitigation_count, 0)

        self.assertFalse(
            self.wrapper.csv_rows[-1]["mitigation_applied"]
        )

        self.assertAlmostEqual(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"],
            50.0,
        )

        # Die höhere tatsächlich abgegebene Rate muss
        # das Depot gegenüber dem Ausgangszustand erhöhen.
        self.assertGreater(
            self.wrapper.estimate_iob(),
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
