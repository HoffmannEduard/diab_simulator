from dataclasses import dataclass, field
import numpy as np
from pymgipsim.VirtualPatient.Models import T1DM
from .SafetyRules import MealSafetyRules
import csv
from pathlib import Path
from .MealContext import MealContext



@dataclass
class WrapperStats:
    """Laufzeitstatistiken der Safety-Bewertung."""

    calls: int = 0

    normal_state_count: int = 0
    risk_state_count: int = 0
    unknown_state_count: int = 0
    unclassified_state_count: int = 0

    safe_action_count: int = 0
    unsafe_action_count: int = 0

    mitigation_count: int = 0

    tir_count: int = 0
    time_below_70_count: int = 0
    time_below_54_count: int = 0
    time_above_180_count: int = 0
    time_above_250_count: int = 0

    bg_sum: float = 0.0
    proposed_insulin_sum: float = 0.0

    risk_counts: dict[str, int] = field(default_factory=dict)
    action_counts: dict[str, int] = field(default_factory=dict)

    @property
    def tir_percent(self):
        return (
            100.0 * self.tir_count / self.calls
            if self.calls else 0.0
        )

    @property
    def time_below_70_minutes(self):
        return self.time_below_70_count * 5.0

    @property
    def time_below_54_minutes(self):
        return self.time_below_54_count * 5.0

    @property
    def time_above_180_minutes(self):
        return self.time_above_180_count * 5.0

    @property
    def time_above_250_minutes(self):
        return self.time_above_250_count * 5.0

    @property
    def mean_bg(self):
        return self.bg_sum / self.calls if self.calls else 0.0

    @property
    def mean_proposed_insulin(self):
        return self.proposed_insulin_sum / self.calls if self.calls else 0.0

    @property
    def risk_state_rate(self):
        return self.risk_state_count / self.calls if self.calls else 0.0

    @property
    def unsafe_action_rate(self):
        return self.unsafe_action_count / self.calls if self.calls else 0.0


@dataclass
class WrapperState:
    """
    Safety Context vor der aktuellen Insulinabgabe.

    IOB bezeichnet hier die noch nicht absorbierte Insulinmenge
    in den Hovorka-Kompartimenten S1 und S2.
    """

    bg: float
    bg_rate: float | None

    iob: float
    iob_excess: float
    diob_dt: float | None

    proposed_insulin: float # zu bewertende Controller-Aktion
    proposed_excess: float

    meal_events: tuple = ()
    gut_glucose_mmol: float = 0.0
    glucose_appearance_mmol_min: float = 0.0


class SimpleSafetyWrapper:
    """
    Runtime-Safety-Wrapper für einen AID-Controller.

    Der Wrapper:
    - bildet den Safety Context,
    - bewertet den Controller-Vorschlag über BaselineSafetyRules,
    - protokolliert UNSAFE-Fälle,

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

        Keine Abhängigkeit von internen MPC-Datenobjekten.
        """

        demographic = scenario_instance.patient.demographic_info

        model_parameters = T1DM.ExtHovorka.Parameters(
            np.asarray(scenario_instance.patient.model.parameters)
        )

        meal_events = []

        for event_type, source in (
            ("Meal", scenario_instance.inputs.meal_carb),
            ("Snack", scenario_instance.inputs.snack_carb),
        ):
            times = source.start_time[patient_idx]
            amounts = source.magnitude[patient_idx]
            durations = source.duration[patient_idx]

            for time, amount, duration in zip(times, amounts, durations):
                meal_events.append((
                    float(time),
                    float(amount),
                    event_type,
                    float(duration)
                ))

        return cls(
            patient_idx=patient_idx,
            tmaxI=float(model_parameters.tmaxI[patient_idx]),
            basal_rate_U_hr=float(demographic.basal[patient_idx]),
            correction_factor=float(
                demographic.correction_bolus[patient_idx]
            ),
            target_bg_mg_dl=target_bg_mg_dl,
            meal_events=meal_events,
            AG=float(model_parameters.AG[patient_idx]),
            tmaxG=float(model_parameters.tmaxG[patient_idx]),
            tmaxGFast=float(model_parameters.tmaxGFast[patient_idx]),
            start_time_min=float(scenario_instance.settings.start_time),
            intervention_enabled=intervention_enabled,
        )


    def __init__(
        self,
        patient_idx=0,
        tmaxI=None,
        basal_rate_U_hr=None,
        correction_factor=None,
        target_bg_mg_dl=None,
        meal_events=None,
        AG=None,
        tmaxG=None,
        tmaxGFast=None,
        start_time_min=0.0,
        intervention_enabled=False,
    ):
        # CSV-Logging
        self.csv_rows = []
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

        # Hovorka-Kompartimente im basalen Gleichgewicht.
        self.S1 = self.basal_rate_U_min * self.tmaxI
        self.S2 = self.basal_rate_U_min * self.tmaxI
        self.iob_basal = self.S1 + self.S2

        self.previous_iob = None

        # Eigene CGM-Historie des Wrappers
        self.current_bg = None
        self.previous_bg = None
        self.current_bg_rate = None

        # Mahlzeitenkontext
        self.meal_context = MealContext(
            meal_events=meal_events,
            AG=AG,
            tmaxG=tmaxG,
            tmaxGFast=tmaxGFast,
            start_time_min=start_time_min,
        )

        self.safety_rules = MealSafetyRules(
            bg_target=self.target_bg_mg_dl,
            max_insulin_rate_mU_min=self.max_insulin_rate_mU_min,
            correction_factor=self.correction_factor,
            basal_rate_U_hr=self.basal_rate_U_hr,
        )

        self.stats = WrapperStats()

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
        Übernimmt die tatsächlich abgegebene Insulinrate in das
        interne IOB-Modell.

        Muss nach evaluate() aufgerufen werden.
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
        """Exportiert alle Safety-Bewertungen als CSV."""

        if not self.csv_rows:
            print("Keine Safety-Daten zum Exportieren vorhanden.")
            return

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = list(self.csv_rows[0].keys())

        with filepath.open(
            mode="w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(self.csv_rows)

        print(f"Safety-CSV gespeichert: {filepath}")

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


    # --------------------------------------------------
    # Observation (CGM-Messwerte, Meals)
    # --------------------------------------------------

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

        self.previous_bg = self.current_bg
        self.current_bg = bg

    def observe_meals(self, current_time_min):
        self.meal_context.observe_meals(current_time_min)
        self.meal_context.update(current_time_min)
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
        Erstellt den Safety Context vor der aktuellen Insulinabgabe.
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

        absorption = self.meal_context.get_absorption_features()

        state = WrapperState(
            bg=float(bg),
            bg_rate=None if bg_rate is None else float(bg_rate),
            iob=float(iob),
            iob_excess=float(iob_excess),
            diob_dt=None if diob_dt is None else float(diob_dt),
            proposed_insulin=float(proposed_insulin),
            proposed_excess=float(proposed_excess),
            meal_events=self.meal_context.get_context(),
            gut_glucose_mmol=absorption["gut_glucose_mmol"],
            glucose_appearance_mmol_min=(
                absorption["glucose_appearance_mmol_min"]
            ),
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
        proposed = state.proposed_insulin

        # HYPOGLYKÄMIE-Risiko behandeln
        if action_assessment == MealSafetyRules.ACTION_UNSAFE_OVERDELIVERY:

            # 1. Kritische Hypoglykämie: Insulin stoppen
            if safety_state in (
                MealSafetyRules.STATE_HYPO_CRITICAL,
                MealSafetyRules.STATE_HYPO_RECOVERING,
            ):
                return 0.0

            # 2. Hypo-Warning: Auf Basalrate begrenzen
            if safety_state in (
                MealSafetyRules.STATE_HYPO_WARNING,
                MealSafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
            ):
                basal_mU_min = self.basal_rate_U_hr * 1000.0 / 60.0
                return min(proposed, basal_mU_min)

            # 3. Technische Maximalrate durchsetzen
            return min(proposed, self.max_insulin_rate_mU_min)

        # HYPERGLYKÄMIE-Risiko behandeln
        # 1. Hyper-Warning: höchstens auf Basalrate anheben
        if action_assessment == MealSafetyRules.ACTION_UNSAFE_UNDERDELIVERY:
            if safety_state ==MealSafetyRules.STATE_HYPER_WARNING:
                basal_mU_min = self.basal_rate_U_min * 1000.0

                return min(
                    max(proposed, basal_mU_min),
                    self.max_insulin_rate_mU_min,
                )
            
            if safety_state == MealSafetyRules.STATE_HYPER_CRITICAL:
                # 2. Hyper-Critical: Korrekturinsulin + Basalrate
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
        Bewertet die vorgeschlagene Insulinaktion anhand
        des zuvor erfassten Safety Contexts.

        Die Insulinrate wird derzeit noch nicht verändert.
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
                MealSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
                MealSafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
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
        self.record_csv_row(state=state, sample=sample, safety_state=safety_state, action_assessment=action_assessment, mitigation_applied=mitigation_applied,)

        # Statistik
        self.update_stats(state=state, safety_state=safety_state, action_assessment=action_assessment, mitigation_applied=mitigation_applied,)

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
        """Protokolliert eine Safety-Bewertung für den CSV-Export."""

        features = self.safety_rules.last_features

        self.csv_rows.append({
            "sample": sample,
            "patient_idx": self.patient_idx,

            # Glukose
            "bg_mg_dl": state.bg,
            "bg_rate_mg_dl_min": state.bg_rate,
            "bg_projected_30_mg_dl": features.get("projected_bg"),

            # Insulindepot
            "iob_U": state.iob,
            "iob_excess_U": state.iob_excess,
            "diob_dt_U_min": state.diob_dt,

            # Mahlzeitenkontext
            "meal_event_count": len(state.meal_events),

            "last_meal_time_min": (
                state.meal_events[-1][0]
                if state.meal_events else None
            ),

            "last_meal_carbs_g": (
                state.meal_events[-1][1]
                if state.meal_events else None
            ),

            "last_meal_type": (
                state.meal_events[-1][2]
                if state.meal_events else None
            ),

            # Modellierte Kohlenhydratabsorption
            "gut_glucose_mmol": state.gut_glucose_mmol,

            "glucose_appearance_mmol_min": (
                state.glucose_appearance_mmol_min
            ),

            "D1Slow_mmol": self.meal_context.D1Slow,
            "D2Slow_mmol": self.meal_context.D2Slow,
            "D1Fast_mmol": self.meal_context.D1Fast,
            "D2Fast_mmol": self.meal_context.D2Fast,

            # Controlleraktion
            "proposed_insulin_mU_min": state.proposed_insulin,
            "proposed_excess_mU_min": state.proposed_excess,
            "mitigation_applied": mitigation_applied,

            # Wird später durch record_delivery() ergänzt
            "delivered_insulin_mU_min": None,

            # Klassifikationen
            "bg_level": features["bg_level"],
            "bg_trend": features["bg_trend"],
            "iob_level": features["iob_level"],
            "iob_trend": features["iob_trend"],
            "safety_state": safety_state,
            "action_assessment": action_assessment,
        })

    def update_stats(
        self,
        state,
        safety_state,
        action_assessment,
        mitigation_applied,
    ):
        """Aktualisiert die Laufzeitstatistiken des Safety Wrappers."""

        stats = self.stats

        # Allgemeine Statistik
        stats.calls += 1
        stats.bg_sum += state.bg
        stats.proposed_insulin_sum += state.proposed_insulin

        # Safety State
        if safety_state == MealSafetyRules.STATE_NORMAL:
            stats.normal_state_count += 1

        elif safety_state == MealSafetyRules.STATE_UNKNOWN:
            stats.unknown_state_count += 1

        else:
            stats.risk_state_count += 1
            stats.risk_counts[safety_state] = (
                stats.risk_counts.get(safety_state, 0) + 1
            )

        # Controller Action
        if action_assessment == MealSafetyRules.ACTION_SAFE:
            stats.safe_action_count += 1

        else:
            stats.unsafe_action_count += 1
            stats.action_counts[action_assessment] = (
                stats.action_counts.get(action_assessment, 0) + 1
            )

        # Tatsächlich veränderte Insulinaktionen
        if mitigation_applied:
            stats.mitigation_count += 1

        # Glukosemetriken
        if 70.0 <= state.bg <= 180.0:
            stats.tir_count += 1

        if state.bg < 70.0:
            stats.time_below_70_count += 1

        if state.bg < 54.0:
            stats.time_below_54_count += 1

        if state.bg > 180.0:
            stats.time_above_180_count += 1

        if state.bg > 250.0:
            stats.time_above_250_count += 1

    def print_summary(self):
        """Zusammenfassung der Safety-Bewertung."""

        stats = self.stats

        print()
        print("========== Safety Wrapper Summary ==========")
        print(f"Patient:                {self.patient_idx}")
        print(f"Wrapper-Aufrufe:        {stats.calls}")

        print()
        print("--- Safety States ---")

        states = [
            MealSafetyRules.STATE_NORMAL,
            MealSafetyRules.STATE_UNKNOWN,
            MealSafetyRules.STATE_UNCLASSIFIED,
            MealSafetyRules.STATE_HYPO_WARNING,
            MealSafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
            MealSafetyRules.STATE_HYPO_CRITICAL,
            MealSafetyRules.STATE_HYPO_RECOVERING,
            MealSafetyRules.STATE_HYPER_WARNING,
            MealSafetyRules.STATE_HYPER_CRITICAL,
            MealSafetyRules.STATE_HYPER_RECOVERING,
        ]

        for safety_state in states:
            if safety_state == MealSafetyRules.STATE_NORMAL:
                count = stats.normal_state_count
            elif safety_state == MealSafetyRules.STATE_UNKNOWN:
                count = stats.unknown_state_count

            elif safety_state == MealSafetyRules.STATE_UNCLASSIFIED:
                count = stats.unclassified_state_count
            else:
                count = stats.risk_counts.get(safety_state, 0)

            percentage = (
                100.0 * count / stats.calls
                if stats.calls else 0.0
            )

            print(
                f"{safety_state:<28}"
                f"{count:>6} ({percentage:>6.2f} %)"
            )

        risk_count = stats.risk_state_count
        risk_percentage = (
            100.0 * risk_count / stats.calls
            if stats.calls else 0.0
        )
        
        print("--------------------------------------------")
        print(
            f"{'TOTAL RISK STATES':<22}"
            f"{risk_count:>6} ({risk_percentage:>6.2f} %)"
        )
        print()
        print("--- Action Assessments ---")
        actions = [
            MealSafetyRules.ACTION_SAFE,
            MealSafetyRules.ACTION_UNSAFE_OVERDELIVERY,
            MealSafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
        ]
        for action in actions:
            if action == MealSafetyRules.ACTION_SAFE:
                count = stats.safe_action_count
            else:
                count = stats.action_counts.get(action, 0)

            percentage = (
                100.0 * count / stats.calls
                if stats.calls else 0.0
            )
            print(
                f"{action:<22}"
                f"{count:>6} ({percentage:>6.2f} %)"
            )
        print()
        print("--- Mitigation ---")
        print(f"Mitigation Count:           {stats.mitigation_count}")

        print()
        print("--- Glucose Metrics ---")

        print(f"TIR (70-180 mg/dL):       {stats.tir_percent:.2f} %")
        print(f"Time below 54 mg/dL:      {stats.time_below_54_minutes:.0f} min")
        print(f"Time below 70 mg/dL:      {stats.time_below_70_minutes:.0f} min")
        print(f"Time above 180 mg/dL:     {stats.time_above_180_minutes:.0f} min")
        print(f"Time above 250 mg/dL:     {stats.time_above_250_minutes:.0f} min")
        print(f"Mean BG:                  {stats.mean_bg:.2f} mg/dL")
        print()
        self.export_csv(
            f"results/safety_patient_{self.patient_idx}.csv"
        )
