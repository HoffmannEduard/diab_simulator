
import math
import unittest

from pymgipsim.Controllers.HCL0.SimpleSafetyWrapper import SimpleSafetyWrapper


class TestBaselineIOB(unittest.TestCase):
    """
    Unit-Tests für die Hovorka-basierten Insulinkompartimente
    und die IOB-Berechnungen des Baseline-Safety-Wrappers.

    Alle Insulinraten werden in mU/min übergeben.
    Die Kompartimentmengen und IOB-Werte werden in U geführt.

    Es wird keine vollständige Simulation benötigt.
    """

    def setUp(self):
        """
        Erstellt einen Wrapper mit bekannten Parametern.

        Basalrate: 1 U/h = 1/60 U/min
        tmaxI: 60 min

        Damit betragen S1 und S2 im basalen
        Gleichgewicht jeweils genau 1 U.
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

        self.basal_mU_min = 1000.0 / 60.0
        self.tau = 60.0

    # --------------------------------------------------
    # Initialisierung und IOB
    # --------------------------------------------------

    def test_initial_compartments_at_basal_equilibrium(self):
        """S1 und S2 starten im basalen Gleichgewicht."""

        self.assertAlmostEqual(self.wrapper.S1, 1.0)
        self.assertAlmostEqual(self.wrapper.S2, 1.0)

    def test_initial_iob_equals_sum_of_compartments(self):
        """IOB entspricht der Summe der beiden Depots."""

        self.assertAlmostEqual(
            self.wrapper.estimate_iob(),
            2.0,
        )

    def test_initial_iob_excess_is_zero(self):
        """Im basalen Gleichgewicht existiert kein IOB-Exzess."""

        self.assertAlmostEqual(
            self.wrapper.estimate_excess_iob(),
            0.0,
        )

    def test_iob_and_excess_after_manual_compartment_change(self):
        """IOB und IOB-Exzess werden korrekt berechnet."""

        self.wrapper.S1 = 1.5
        self.wrapper.S2 = 1.2

        self.assertAlmostEqual(
            self.wrapper.estimate_iob(),
            2.7,
        )

        self.assertAlmostEqual(
            self.wrapper.estimate_excess_iob(),
            0.7,
        )

    # --------------------------------------------------
    # Basales Gleichgewicht
    # --------------------------------------------------

    def test_constant_basal_preserves_equilibrium(self):
        """
        Eine konstante Basalrate muss das
        initiale Gleichgewicht erhalten.
        """

        for _ in range(24):
            self.wrapper.update_insulin_compartments(
                insulin_rate_mU_min=self.basal_mU_min,
                interval_minutes=5,
            )

        self.assertAlmostEqual(
            self.wrapper.S1,
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            self.wrapper.S2,
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            self.wrapper.estimate_excess_iob(),
            0.0,
            places=10,
        )

    # --------------------------------------------------
    # Analytische Fortschreibung
    # --------------------------------------------------

    def test_zero_insulin_first_compartment(self):
        """
        Bei Insulinstopp gilt für S1:

        S1(t + dt) = exp(-dt/tau) * S1(t)
        """

        dt = 5.0

        expected = math.exp(-dt / self.tau)

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=0.0,
            interval_minutes=dt,
        )

        self.assertAlmostEqual(
            self.wrapper.S1,
            expected,
            places=10,
        )

    def test_zero_insulin_second_compartment(self):
        """
        Bei Insulinstopp gilt für S2:

        S2(t + dt) = exp(-dt/tau)
                     * (S2(t) + S1(t) * dt/tau)
        """

        dt = 5.0

        expected = (
            math.exp(-dt / self.tau)
            * (1.0 + dt / self.tau)
        )

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=0.0,
            interval_minutes=dt,
        )

        self.assertAlmostEqual(
            self.wrapper.S2,
            expected,
            places=10,
        )

    def test_constant_input_first_compartment(self):
        """
        Analytische Referenz für S1 bei
        einer konstanten Eingangsrate.
        """

        dt = 5.0
        insulin_rate_mU_min = 50.0

        u = insulin_rate_mU_min / 1000.0
        a = math.exp(-dt / self.tau)

        expected = (
            a * 1.0
            + u * self.tau * (1.0 - a)
        )

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=insulin_rate_mU_min,
            interval_minutes=dt,
        )

        self.assertAlmostEqual(
            self.wrapper.S1,
            expected,
            places=10,
        )

    def test_constant_input_second_compartment(self):
        """
        Analytische Referenz für S2 bei
        einer konstanten Eingangsrate.
        """

        dt = 5.0
        insulin_rate_mU_min = 50.0

        u = insulin_rate_mU_min / 1000.0
        x = dt / self.tau
        a = math.exp(-x)

        expected = (
            a * (1.0 + x)
            + u * self.tau
            * (1.0 - a * (1.0 + x))
        )

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=insulin_rate_mU_min,
            interval_minutes=dt,
        )

        self.assertAlmostEqual(
            self.wrapper.S2,
            expected,
            places=10,
        )

    def test_overbasal_delivery_increases_iob(self):
        """Zusätzliches Insulin muss den IOB-Exzess erhöhen."""

        initial_iob = self.wrapper.estimate_iob()

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=50.0,
            interval_minutes=5,
        )

        self.assertGreater(
            self.wrapper.estimate_iob(),
            initial_iob,
        )

        self.assertGreater(
            self.wrapper.estimate_excess_iob(),
            0.0,
        )

    def test_insulin_stop_reduces_iob(self):
        """Ein Insulinstopp reduziert den IOB-Wert."""

        initial_iob = self.wrapper.estimate_iob()

        self.wrapper.update_insulin_compartments(
            insulin_rate_mU_min=0.0,
            interval_minutes=5,
        )

        self.assertLess(
            self.wrapper.estimate_iob(),
            initial_iob,
        )

        self.assertLess(
            self.wrapper.estimate_excess_iob(),
            0.0,
        )

    def test_time_step_consistency(self):
        """
        Zwei Schritte zu je fünf Minuten müssen
        bei konstanter Eingangsrate dasselbe Ergebnis
        liefern wie ein Schritt über zehn Minuten.
        """

        wrapper_two_steps = SimpleSafetyWrapper(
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

        wrapper_one_step = SimpleSafetyWrapper(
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

        for _ in range(2):
            wrapper_two_steps.update_insulin_compartments(
                insulin_rate_mU_min=50.0,
                interval_minutes=5,
            )

        wrapper_one_step.update_insulin_compartments(
            insulin_rate_mU_min=50.0,
            interval_minutes=10,
        )

        self.assertAlmostEqual(
            wrapper_two_steps.S1,
            wrapper_one_step.S1,
            places=10,
        )

        self.assertAlmostEqual(
            wrapper_two_steps.S2,
            wrapper_one_step.S2,
            places=10,
        )

    # --------------------------------------------------
    # IOB-Änderungsrate
    # --------------------------------------------------

    def test_first_diob_dt_is_none(self):
        """Für den ersten Messzeitpunkt fehlt der Vorwert."""

        result = self.wrapper.estimate_diob_dt(
            current_iob=2.0,
            interval_minutes=5,
        )

        self.assertIsNone(result)

    def test_diob_dt_uses_correct_units(self):
        """
        Ein Anstieg von 2,0 auf 2,5 U
        über fünf Minuten entspricht 0,1 U/min.
        """

        self.wrapper.estimate_diob_dt(
            current_iob=2.0,
            interval_minutes=5,
        )

        result = self.wrapper.estimate_diob_dt(
            current_iob=2.5,
            interval_minutes=5,
        )

        self.assertAlmostEqual(
            result,
            0.1,
        )

    # --------------------------------------------------
    # Ungültige Eingaben
    # --------------------------------------------------

    def test_negative_insulin_rate_raises_error(self):
        """Negative Insulinraten werden zurückgewiesen."""

        with self.assertRaises(ValueError):
            self.wrapper.update_insulin_compartments(
                insulin_rate_mU_min=-1.0,
                interval_minutes=5,
            )

    def test_zero_interval_raises_error(self):
        """Ein Zeitintervall von null ist unzulässig."""

        with self.assertRaises(ValueError):
            self.wrapper.update_insulin_compartments(
                insulin_rate_mU_min=50.0,
                interval_minutes=0,
            )

    def test_negative_interval_raises_error(self):
        """Negative Zeitintervalle sind unzulässig."""

        with self.assertRaises(ValueError):
            self.wrapper.estimate_diob_dt(
                current_iob=2.0,
                interval_minutes=-5,
            )

    # --------------------------------------------------
    # Rückführung der tatsächlich abgegebenen Rate
    # --------------------------------------------------

    def test_record_delivery_updates_iob(self):
        """
        record_delivery() muss die tatsächlich
        abgegebene Insulinrate im Depot berücksichtigen.
        """

        initial_iob = self.wrapper.estimate_iob()

        self.wrapper.record_delivery(
            insulin_rate_mU_min=50.0,
            interval_minutes=5,
        )

        self.assertGreater(
            self.wrapper.estimate_iob(),
            initial_iob,
        )

    def test_record_delivery_updates_csv(self):
        """
        Die tatsächlich abgegebene Rate muss nach
        evaluate() in die letzte CSV-Zeile eingetragen werden.
        """

        self.wrapper.observe(
            bg_mg_dl=110.0,
            interval_minutes=5,
        )

        proposed = 50.0

        self.wrapper.evaluate(
            proposed_insulin=proposed,
            sample=0,
            interval_minutes=5,
        )

        self.assertIsNone(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"]
        )

        self.wrapper.record_delivery(
            insulin_rate_mU_min=25.0,
            interval_minutes=5,
        )

        self.assertAlmostEqual(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"],
            25.0,
        )

    def test_record_delivery_uses_actual_not_proposed_rate(self):
        """
        Das Insulindepot muss mit der tatsächlich
        abgegebenen Rate fortgeschrieben werden,
        nicht mit dem ursprünglichen MPC-Vorschlag.
        """

        self.wrapper.observe(
            bg_mg_dl=65.0,
            interval_minutes=5,
        )

        proposed_rate = 50.0

        delivered_rate = self.wrapper.evaluate(
            proposed_insulin=proposed_rate,
            sample=0,
            interval_minutes=5,
        )

        self.assertAlmostEqual(delivered_rate, 0.0)

        self.wrapper.record_delivery(
            insulin_rate_mU_min=delivered_rate,
            interval_minutes=5,
        )

        # Referenz: kein neues Insulin bei Insulinstopp
        dt = 5.0
        a = math.exp(-dt / self.tau)
        x = dt / self.tau

        expected_S1 = a
        expected_S2 = a * (1.0 + x)

        self.assertAlmostEqual(
            self.wrapper.S1,
            expected_S1,
            places=10,
        )

        self.assertAlmostEqual(
            self.wrapper.S2,
            expected_S2,
            places=10,
        )

        self.assertAlmostEqual(
            self.wrapper.csv_rows[-1]["delivered_insulin_mU_min"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
