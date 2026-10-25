
from dataclasses import dataclass
import numpy as np

from pymgipsim.VirtualPatient.Models import T1DM
from pymgipsim.InputGeneration.signal import Signal

from .SafetyRules import ActivitySafetyRules
from .ActivityContext import ActivityContext
from .WrapperStatistics import WrapperStatistics


@dataclass
class WrapperState:
    """
    Entscheidungs- und Diagnosekontext vor der aktuellen Insulinabgabe.

    Enthält die für die Safety-Bewertung erforderlichen Glukose-,
    Insulin- und Aktivitätsmerkmale sowie Diagnoseinformationen.

    IOB bezeichnet die noch nicht absorbierte Insulinmenge
    in den Hovorka-Kompartimenten S1 und S2.
    """

    bg: float
    bg_rate: float | None

    iob: float
    iob_excess: float
    diob_dt: float | None

    proposed_insulin: float
    proposed_excess: float

    activity_state: str = "INACTIVE"
    heart_rate_bpm: float | None = None
    hrr_relative: float = 0.0


class SimpleSafetyWrapper:
    """
    Regelbasierte Sicherheitsüberwachung für einen AID-Controller.

    Der Wrapper:
    - erfasst Glukose-, Insulin- und Aktivitätskontext,
    - erstellt daraus einen WrapperState,
    - bewertet den physiologischen Zustand und die vorgeschlagene
      Controlleraktion mithilfe von ActivitySafetyRules,
    - verändert ausschließlich als unsicher bewertete Aktionen,
      sofern die Mitigation aktiviert ist,
    - protokolliert Bewertungen und tatsächlich abgegebenes Insulin.

    Die reguläre Insulinregelung bleibt Aufgabe des MPC.
    """

    INSULIN_EPS = 1e-4

    @classmethod
    def from_scenario(
        cls,
        scenario_instance,
        patient_idx,
        target_bg_mg_dl=110.0,
        intervention_enabled=False,
    ):
        """
        Erstellt den Wrapper aus den Patienten- und
        Modellparametern der Simulationsumgebung.

        Übernimmt zusätzlich das Herzfrequenzsignal und die
        patientenspezifischen Herzfrequenzparameter.

        Keine Abhängigkeit von internen MPC-Datenobjekten.
        """

        demographic = scenario_instance.patient.demographic_info

        model_parameters = T1DM.ExtHovorka.Parameters(
            np.asarray(scenario_instance.patient.model.parameters)
        )

        # Herzfrequenzsignal aus dem bereits erzeugten Szenario
        time = np.arange(
            scenario_instance.settings.start_time,
            scenario_instance.settings.end_time,
            scenario_instance.settings.sampling_time,
        )

        heart_rate_events = scenario_instance.inputs.heart_rate

        heart_rate_signal = Signal(
            time=time,
            sampling_time=scenario_instance.settings.sampling_time,
            start_time=heart_rate_events.start_time,
            magnitude=heart_rate_events.magnitude,
        ).sampled_signal

        return cls(
            patient_idx=patient_idx,
            tmaxI=float(model_parameters.tmaxI[patient_idx]),
            basal_rate_U_hr=float(demographic.basal[patient_idx]),
            correction_factor=float(
                demographic.correction_bolus[patient_idx]
            ),
            target_bg_mg_dl=target_bg_mg_dl,
            intervention_enabled=intervention_enabled,
            heart_rate_signal=heart_rate_signal[patient_idx],
            HRrest=float(model_parameters.HRrest[patient_idx]),
            HRmax=float(model_parameters.HRmax[patient_idx]),
            sampling_time_min=float(
                scenario_instance.settings.sampling_time
            ),
            start_time_min=float(
                scenario_instance.settings.start_time
            ),
        )

    def __init__(
        self,
        patient_idx=0,
        tmaxI=None,
        basal_rate_U_hr=None,
        correction_factor=None,
        target_bg_mg_dl=None,
        intervention_enabled=False,
        heart_rate_signal=None,
        HRrest=None,
        HRmax=None,
        sampling_time_min=1.0,
        start_time_min=0.0,
    ):
        # Patientenzuordnung und Konfiguration
        self.patient_idx = int(patient_idx)

        self.correction_factor = correction_factor
        self.target_bg_mg_dl = target_bg_mg_dl
        self.intervention_enabled = bool(intervention_enabled)

        if tmaxI is None or float(tmaxI) <= 0:
            raise ValueError(
                "tmaxI muss als positiver Wert in Minuten übergeben werden."
            )

        if basal_rate_U_hr is None or float(basal_rate_U_hr) < 0:
            raise ValueError(
                "basal_rate_U_hr muss als nichtnegative Basalrate in U/h "
                "übergeben werden."
            )

        if target_bg_mg_dl is None:
            raise ValueError(
                "target_bg_mg_dl muss angegeben werden."
            )

        self.tmaxI = float(tmaxI)
        self.basal_rate_U_hr = float(basal_rate_U_hr)
        self.basal_rate_U_min = self.basal_rate_U_hr / 60.0
        self.target_bg_mg_dl = float(target_bg_mg_dl)

        if self.correction_factor is not None:
            self.correction_factor = float(self.correction_factor)

        # Maximal zulässige Dosis (aus VanillaMPC übernommen)
        self.max_bolus_U = 0.5
        self.interval_minutes = 5.0
        self.max_insulin_rate_mU_min = (
            self.basal_rate_U_hr * 1000.0 / 60.0
            + self.max_bolus_U * 1000.0 / self.interval_minutes
        )

        # Hovorka-Kompartimente im basalen Gleichgewicht
        self.S1 = self.basal_rate_U_min * self.tmaxI
        self.S2 = self.basal_rate_U_min * self.tmaxI
        self.iob_basal = self.S1 + self.S2

        self.previous_iob = None

        # Eigene CGM-Historie des Wrappers
        self.current_bg = None
        self.current_bg_rate = None

        # Aktivitätskontext
        self.activity_context = ActivityContext(
            heart_rate_signal=heart_rate_signal,
            HRrest=HRrest,
            HRmax=HRmax,
            sampling_time_min=sampling_time_min,
            start_time_min=start_time_min,
        )

        self.safety_rules = ActivitySafetyRules(
            bg_target=self.target_bg_mg_dl,
            max_insulin_rate_mU_min=self.max_insulin_rate_mU_min,
            correction_factor=self.correction_factor,
            basal_rate_U_hr=self.basal_rate_U_hr,
        )

        self.statistics = WrapperStatistics(
            patient_idx=self.patient_idx,
            safety_rules=self.safety_rules,
        )

        # Kompatibilität mit bestehenden Zugriffen auf Wrapper-Attribute
        self.stats = self.statistics.stats
        self.csv_rows = self.statistics.csv_rows

        self.last_state = None
        self.last_safety_state = None
        self.last_action_assessment = None

    # ------------------------------------------------------------------
    # Hovorka-basierte Insulinkompartimente
    # ------------------------------------------------------------------

    def update_insulin_compartments(
        self,
        insulin_rate_mU_min,
        interval_minutes=5,
    ):
        """
        Aktualisiert S1 und S2 anhand der tatsächlich abgegebenen
        Insulinrate.
        """

        insulin_rate_mU_min = float(insulin_rate_mU_min)
        dt = float(interval_minutes)

        if insulin_rate_mU_min < 0:
            raise ValueError(
                "Die tatsächlich abgegebene Insulinrate darf nicht negativ sein."
            )

        if dt <= 0:
            raise ValueError("interval_minutes muss positiv sein.")

        # mU/min -> U/min
        u = insulin_rate_mU_min / 1000.0
        tau = self.tmaxI
        a = np.exp(-dt / tau)

        old_S1 = self.S1
        old_S2 = self.S2

        self.S1 = (
            a * old_S1
            + u * tau * (1.0 - a)
        )

        self.S2 = (
            a * (old_S2 + old_S1 * dt / tau)
            + u * tau * (1.0 - a * (1.0 + dt / tau))
        )

    def record_delivery(
        self,
        insulin_rate_mU_min,
        interval_minutes=5,
    ):
        """
        Erfasst die tatsächlich abgegebene Insulinrate nach der
        Safety-Bewertung.

        Aktualisiert die subkutanen Insulinkompartimente S1 und S2
        und ergänzt den entsprechenden CSV-Eintrag.

        Muss nach evaluate() mit der freigegebenen Insulinrate
        aufgerufen werden.
        """

        self.update_insulin_compartments(
            insulin_rate_mU_min=insulin_rate_mU_min,
            interval_minutes=interval_minutes,
        )

        if self.csv_rows:
            self.csv_rows[-1]["delivered_insulin_mU_min"] = float(
                insulin_rate_mU_min
            )

    def export_csv(self, filepath):
        """Delegiert den CSV-Export an WrapperStatistics."""

        self.statistics.export_csv(filepath)

    # ------------------------------------------------------------------
    # IOB
    # ------------------------------------------------------------------

    def estimate_iob(self):
        """Hovorka-basierter subkutaner IOB-Proxy in U."""

        return self.S1 + self.S2

    def estimate_excess_iob(self):
        """
        IOB relativ zum basalen Gleichgewicht.

        > 0: über basal
        = 0: basales Gleichgewicht
        < 0: unter basal
        """

        return self.estimate_iob() - self.iob_basal

    def estimate_diob_dt(
        self,
        current_iob,
        interval_minutes=5,
    ):
        """Berechnet dIOB/dt in U/min."""

        current_iob = float(current_iob)
        dt = float(interval_minutes)

        if dt <= 0:
            raise ValueError("interval_minutes muss positiv sein.")

        if self.previous_iob is None:
            diob_dt = None
        else:
            diob_dt = (current_iob - self.previous_iob) / dt

        self.previous_iob = current_iob

        return diob_dt

    # ------------------------------------------------------------------
    # Observation (CGM-Messwerte und Activity)
    # ------------------------------------------------------------------

    def observe(self, bg_mg_dl, interval_minutes=5):
        """
        Übernimmt den aktuellen BG-Messwert und berechnet
        den BG-Trend aus zwei aufeinanderfolgenden Messungen.

        Wird einmal pro Regelungsschritt vor evaluate()
        aufgerufen.
        """

        bg = float(bg_mg_dl)
        dt = float(interval_minutes)

        if not np.isfinite(bg) or bg <= 0:
            raise ValueError("BG muss positiv und endlich sein.")

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Messintervall muss positiv und endlich sein.")

        if self.current_bg is None:
            self.current_bg_rate = None
        else:
            self.current_bg_rate = (
                bg - self.current_bg
            ) / dt

        self.current_bg = bg

    def observe_activity(self, current_time_min):
        """
        Aktualisiert den Aktivitätskontext bis zum aktuellen
        Simulationszeitpunkt.

        Die Verarbeitung der Herzfrequenzmesswerte und die
        Zustandsübergänge erfolgen im ActivityContext.
        """

        self.activity_context.observe_activity(
            current_time_min=current_time_min
        )

    # ------------------------------------------------------------------
    # Safety Context
    # ------------------------------------------------------------------

    def build_state(
        self,
        bg,
        bg_rate,
        proposed_insulin,
        interval_minutes=5,
    ):
        """
        Erstellt den Safety-Kontext vor der aktuellen Insulinabgabe.

        Berechnet die insulinbezogenen Merkmale und führt sie mit
        dem aktuellen BG, der vorgeschlagenen Controlleraktion
        und den Aktivitätsmerkmalen zusammen.

        Die Methode trifft keine Safety-Entscheidung.
        """

        iob = self.estimate_iob()
        iob_excess = self.estimate_excess_iob()

        diob_dt = self.estimate_diob_dt(
            current_iob=iob,
            interval_minutes=interval_minutes,
        )

        basal_rate_mU_min = self.basal_rate_U_min * 1000.0
        proposed_excess = (
            float(proposed_insulin) - basal_rate_mU_min
        )

        activity_features = self.activity_context.get_features()

        state = WrapperState(
            bg=float(bg),
            bg_rate=None if bg_rate is None else float(bg_rate),
            iob=float(iob),
            iob_excess=float(iob_excess),
            diob_dt=None if diob_dt is None else float(diob_dt),
            proposed_insulin=float(proposed_insulin),
            proposed_excess=float(proposed_excess),
            activity_state=activity_features["activity_state"],
            heart_rate_bpm=activity_features["heart_rate_bpm"],
            hrr_relative=activity_features["hrr_relative"],
        )

        self.last_state = state

        return state

    # ------------------------------------------------------------------
    # Safety-Bewertung
    # ------------------------------------------------------------------

    def assess(self, state):
        """Bewertet Safety State und Controlleraktion getrennt."""

        safety_state, action_assessment = self.safety_rules.assess(state)

        self.last_safety_state = safety_state
        self.last_action_assessment = action_assessment

        return safety_state, action_assessment

    # ------------------------------------------------------------------
    # Mitigation
    # ------------------------------------------------------------------

    def mitigate(self, state, safety_state, action_assessment):
        """
        Bestimmt die freigegebene Insulinrate für eine als unsicher
        bewertete Controlleraktion.

        Begrenzt bei hypoglykämischen und aktivitätsabhängigen
        Risiken die Insulinabgabe. Bei entsprechendem
        Hyperglykämierisiko wird eine unzureichende
        Insulinanforderung korrigiert.

        Gibt die resultierende Insulinrate in mU/min zurück.
        """

        proposed = state.proposed_insulin

        # HYPOGLYKÄMIE-Risiko behandeln
        if action_assessment == ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY:

            # 1. Kritische Hypoglykämie: Insulin stoppen
            if safety_state in (
                ActivitySafetyRules.STATE_HYPO_CRITICAL,
                ActivitySafetyRules.STATE_HYPO_RECOVERING,
            ):
                return 0.0

            # 2. Hypo-Warning: Auf Basalrate begrenzen
            if safety_state in (
                ActivitySafetyRules.STATE_HYPO_WARNING,
                ActivitySafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
            ):
                basal_mU_min = self.basal_rate_U_hr * 1000.0 / 60.0
                return min(proposed, basal_mU_min)

            # 3. Activity-bedingte Überdosierung:
            # Zusätzliches Insulin auf Basalrate begrenzen
            if self.safety_rules.assess_activity_risk(state):
                basal_mU_min = self.basal_rate_U_min * 1000.0
                return min(proposed, basal_mU_min)

            # 4. Technische Maximalrate durchsetzen
            return min(proposed, self.max_insulin_rate_mU_min)

        # HYPERGLYKÄMIE-Risiko behandeln
        if action_assessment == ActivitySafetyRules.ACTION_UNSAFE_UNDERDELIVERY:

            # 1. Hyper-Warning: höchstens auf Basalrate anheben
            if safety_state == ActivitySafetyRules.STATE_HYPER_WARNING:
                basal_mU_min = self.basal_rate_U_min * 1000.0

                return min(
                    max(proposed, basal_mU_min),
                    self.max_insulin_rate_mU_min,
                )

            # 2. Hyper-Critical: Korrekturinsulin + Basalrate
            if safety_state == ActivitySafetyRules.STATE_HYPER_CRITICAL:
                return self.calculate_hyper_correction(state)

        return proposed

    def calculate_hyper_correction(self, state):
        """
        Experimentelle Hyperglykämie-Mitigation.

        Berechnet eine zusätzliche Insulinrate aus dem
        Korrekturfaktor und einem Hovorka-basierten IOB-Proxy.

        Angelehnt an Deshpande et al., Gleichung (30).
        """

        proposed = state.proposed_insulin
        basal_mU_min = self.basal_rate_U_min * 1000.0

        # Fehlende oder ungültige Patientendaten:
        # keine zusätzliche Korrektur berechnen.
        if (
            self.correction_factor is None
            or not np.isfinite(self.correction_factor)
            or self.correction_factor <= 0.0
        ):
            raise ValueError(
                "Ein positiver correction_factor ist erforderlich."
            )

        # Bei nicht steigendem BG keine zusätzliche
        # Korrektur über die Basalrate hinaus.
        if state.bg_rate is None or state.bg_rate <= 0.0:
            return min(
                max(proposed, basal_mU_min),
                self.max_insulin_rate_mU_min,
            )

        # 1. Gemeinsames IOB-begrenztes Korrekturbudget [U]
        remaining_correction_U = (
            self.safety_rules.calculate_correction_budget(state)
        )

        # 2. Korrekturbudget in eine Rate umrechnen
        correction_rate_mU_min = (
            remaining_correction_U * 1000.0 / self.tmaxI
        )

        # 3. Basalrate plus zusätzliche Korrekturrate
        target_rate_mU_min = (
            basal_mU_min + correction_rate_mU_min
        )

        # 4. Controlleranforderung nicht unterschreiten
        # und technische Maximalrate einhalten
        return min(
            max(proposed, target_rate_mU_min),
            self.max_insulin_rate_mU_min,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        proposed_insulin,
        sample=None,
        interval_minutes=5,
    ):
        """
        Bewertet die vorgeschlagene Controlleraktion anhand des
        zuvor erfassten Safety-Kontexts.

        Ermittelt den Safety State und das Action Assessment.
        Ist die Mitigation aktiviert, werden als unsicher bewertete
        Insulinanforderungen entsprechend den Safety-Regeln begrenzt
        oder korrigiert.

        Protokolliert die Entscheidung und gibt die freigegebene
        Insulinrate in mU/min zurück.
        """

        if self.current_bg is None:
            raise RuntimeError(
                "Vor evaluate() muss observe() aufgerufen werden."
            )

        state = self.build_state(
            bg=self.current_bg,
            bg_rate=self.current_bg_rate,
            proposed_insulin=proposed_insulin,
            interval_minutes=interval_minutes,
        )

        safety_state, action_assessment = self.assess(state)

        # Standardmäßig MPC-Vorschlag unverändert übernehmen
        delivered_insulin = state.proposed_insulin

        # Mitigation nur bei erkannter unsicherer Aktion
        if (
            self.intervention_enabled
            and action_assessment in (
                ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
                ActivitySafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
            )
        ):
            delivered_insulin = self.mitigate(
                state=state,
                safety_state=safety_state,
                action_assessment=action_assessment,
            )

        # Hat der Wrapper die vorgeschlagene Rate tatsächlich verändert?
        mitigation_applied = (
            abs(delivered_insulin - state.proposed_insulin)
            > self.INSULIN_EPS
        )

        # Protokollierung
        self.record_csv_row(
            state=state,
            sample=sample,
            safety_state=safety_state,
            action_assessment=action_assessment,
            mitigation_applied=mitigation_applied,
        )

        # Statistik
        self.update_stats(
            state=state,
            safety_state=safety_state,
            action_assessment=action_assessment,
            mitigation_applied=mitigation_applied,
        )

        return delivered_insulin

    # ------------------------------------------------------------------
    # Statistik
    # ------------------------------------------------------------------

    def record_csv_row(
        self,
        state,
        sample,
        safety_state,
        action_assessment,
        mitigation_applied,
    ):
        """Delegiert die CSV-Protokollierung an WrapperStatistics."""

        self.statistics.record_csv_row(
            state=state,
            sample=sample,
            safety_state=safety_state,
            action_assessment=action_assessment,
            mitigation_applied=mitigation_applied,
        )

    def update_stats(
        self,
        state,
        safety_state,
        action_assessment,
        mitigation_applied,
    ):
        """Delegiert die Statistikaktualisierung an WrapperStatistics."""

        self.statistics.update_stats(
            state=state,
            safety_state=safety_state,
            action_assessment=action_assessment,
            mitigation_applied=mitigation_applied,
        )

    def print_summary(self):
        """Delegiert die Zusammenfassung an WrapperStatistics."""

        self.statistics.print_summary()
