
from dataclasses import dataclass, field
import csv
from pathlib import Path

from .SafetyRules import ActivitySafetyRules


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
    def risk_state_rate(self):
        return self.risk_state_count / self.calls if self.calls else 0.0

    @property
    def unsafe_action_rate(self):
        return self.unsafe_action_count / self.calls if self.calls else 0.0


class WrapperStatistics:
    """
    Verwaltet die CSV-Protokollierung und Laufzeitstatistik
    der Safety-Bewertungen.

    Erfasst physiologische Zustände, Aktivitätsmerkmale,
    Aktionsbewertungen, Mitigationen und Glukosemetriken.

    Die Klasse trifft keine eigenständigen Safety- oder
    Insulindosierungsentscheidungen.
    """

    def __init__(self, patient_idx, safety_rules):
        self.patient_idx = int(patient_idx)
        self.safety_rules = safety_rules

        self.stats = WrapperStats()
        self.csv_rows = []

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
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(self.csv_rows)

        print(f"Safety-CSV gespeichert: {filepath}")

    def record_csv_row(
        self,
        state,
        sample,
        safety_state,
        action_assessment,
        mitigation_applied,
    ):
        """
        Speichert die Safety-Bewertung eines Regelungsschritts.

        Protokolliert den physiologischen Kontext, die
        Aktivitätsmerkmale, die Controlleranforderung
        und die Safety-Entscheidung.

        Die tatsächlich abgegebene Insulinrate wird nachträglich
        durch SimpleSafetyWrapper.record_delivery() ergänzt.
        """

        features = self.safety_rules.last_features
        activity_risk = self.safety_rules.assess_activity_risk(state)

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

            # Aktivitätskontext
            "activity_state": state.activity_state,
            "heart_rate_bpm": state.heart_rate_bpm,
            "hrr_relative": state.hrr_relative,
            "activity_risk": activity_risk,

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

        # Safety State
        if safety_state == ActivitySafetyRules.STATE_NORMAL:
            stats.normal_state_count += 1

        elif safety_state == ActivitySafetyRules.STATE_UNKNOWN:
            stats.unknown_state_count += 1

        else:
            stats.risk_state_count += 1
            stats.risk_counts[safety_state] = (
                stats.risk_counts.get(safety_state, 0) + 1
            )

        # Controller Action
        if action_assessment == ActivitySafetyRules.ACTION_SAFE:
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
            ActivitySafetyRules.STATE_NORMAL,
            ActivitySafetyRules.STATE_UNKNOWN,
            ActivitySafetyRules.STATE_UNCLASSIFIED,
            ActivitySafetyRules.STATE_HYPO_WARNING,
            ActivitySafetyRules.STATE_HYPO_WARNING_ACCUMULATING,
            ActivitySafetyRules.STATE_HYPO_CRITICAL,
            ActivitySafetyRules.STATE_HYPO_RECOVERING,
            ActivitySafetyRules.STATE_HYPER_WARNING,
            ActivitySafetyRules.STATE_HYPER_CRITICAL,
            ActivitySafetyRules.STATE_HYPER_RECOVERING,
            ActivitySafetyRules.STATE_ACTIVITY_WARNING,
            ActivitySafetyRules.STATE_ACTIVITY_RECOVERY_WARNING,
        ]

        for safety_state in states:
            if safety_state == ActivitySafetyRules.STATE_NORMAL:
                count = stats.normal_state_count

            elif safety_state == ActivitySafetyRules.STATE_UNKNOWN:
                count = stats.unknown_state_count

            elif safety_state == ActivitySafetyRules.STATE_UNCLASSIFIED:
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
            ActivitySafetyRules.ACTION_SAFE,
            ActivitySafetyRules.ACTION_UNSAFE_OVERDELIVERY,
            ActivitySafetyRules.ACTION_UNSAFE_UNDERDELIVERY,
        ]

        for action in actions:
            if action == ActivitySafetyRules.ACTION_SAFE:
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
