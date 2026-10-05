from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .SafetyRules import BaselineSafetyRules


@dataclass
class WrapperStats:
    """Laufzeitstatistiken der Safety-Bewertung."""

    calls: int = 0
    safe_count: int = 0
    unsafe_count: int = 0

    bg_sum: float = 0.0
    proposed_insulin_sum: float = 0.0

    rule_counts: dict[str, int] = field(default_factory=dict)

    @property
    def mean_bg(self):
        return self.bg_sum / self.calls if self.calls else 0.0

    @property
    def mean_proposed_insulin(self):
        return self.proposed_insulin_sum / self.calls if self.calls else 0.0

    @property
    def unsafe_rate(self):
        return self.unsafe_count / self.calls if self.calls else 0.0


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

    proposed_insulin: float
    proposed_excess: float


class SafetyDecision(Enum):
    """Ergebnis der Safety-Bewertung."""

    SAFE = "SAFE"
    UNSAFE = "UNSAFE"


class SimpleSafetyWrapper:
    """
    Runtime-Safety-Wrapper für einen AID-Controller.

    Der Wrapper:
    - bildet den Safety Context,
    - bewertet den Controller-Vorschlag über BaselineSafetyRules,
    - protokolliert UNSAFE-Fälle,
    - verändert die Insulinabgabe derzeit noch nicht.

    Die Mitigation ist vorbereitet, aber noch nicht aktiv.
    """

    def __init__(
        self,
        bg_high_threshold=180.0,
        patient_idx=0,
        print_every=12,
        tmaxI=None,
        basal_rate_U_hr=None,
        correction_factor=None,
        target_bg_mg_dl=None,
        intervention_enabled=False,
    ):
        self.bg_high_threshold = float(bg_high_threshold)
        self.patient_idx = int(patient_idx)
        self.print_every = max(1, int(print_every))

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

        # Hovorka-Kompartimente im basalen Gleichgewicht.
        self.S1 = self.basal_rate_U_min * self.tmaxI
        self.S2 = self.basal_rate_U_min * self.tmaxI
        self.iob_basal = self.S1 + self.S2

        self.previous_iob = None

        self.safety_rules = BaselineSafetyRules(
            bg_low_threshold=75.0,
            bg_high_threshold=self.bg_high_threshold,
        )

        self.stats = WrapperStats()

        self.last_state = None
        self.last_decision = None
        self.last_rule_id = None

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

    def calculate_iob_allowance(self, bg, iob_excess):
        """
        Berechnet die maximal zusätzlich zulässige Insulinmenge
        oberhalb der Basalversorgung.

        Diese Größe wird für die spätere Mitigation vorbereitet,
        aktuell aber noch nicht angewendet.
        """

        if self.correction_factor is None:
            return None

        return max(
            (bg - self.target_bg_mg_dl) / self.correction_factor
            - iob_excess,
            0.0,
        )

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

        state = WrapperState(
            bg=float(bg),
            bg_rate=None if bg_rate is None else float(bg_rate),
            iob=float(iob),
            iob_excess=float(iob_excess),
            diob_dt=None if diob_dt is None else float(diob_dt),
            proposed_insulin=float(proposed_insulin),
            proposed_excess=float(proposed_excess),
        )

        self.last_state = state

        return state

    # ------------------------------------------------------------------
    # Safety-Bewertung
    # ------------------------------------------------------------------

    def decide(self, state):
        """Bewertet den Zustand über das Baseline-Regelwerk."""

        unsafe, rule_id = self.safety_rules.assess(state)

        self.last_rule_id = rule_id

        if unsafe:
            return SafetyDecision.UNSAFE

        return SafetyDecision.SAFE

    def evaluate(
        self,
        bg,
        proposed_insulin,
        bg_rate=None,
        sample=None,
        interval_minutes=5,
    ):
        """
        Bewertet den Controller-Vorschlag.

        Bei UNSAFE wird der erkannte Fall ausgegeben.
        Die Insulinrate wird aktuell noch nicht verändert.
        """

        state = self.build_state(
            bg=bg,
            bg_rate=bg_rate,
            proposed_insulin=proposed_insulin,
            interval_minutes=interval_minutes,
        )

        # Für spätere Mitigation bereits verfügbar.
        allowable_extra_insulin_U = self.calculate_iob_allowance(
            bg=state.bg,
            iob_excess=state.iob_excess,
        )

        decision = self.decide(state)
        self.last_decision = decision

        # Statistik
        self.stats.calls += 1
        self.stats.bg_sum += state.bg
        self.stats.proposed_insulin_sum += state.proposed_insulin

        if decision == SafetyDecision.UNSAFE:
            self.stats.unsafe_count += 1

            if self.last_rule_id is not None:
                self.stats.rule_counts[self.last_rule_id] = (
                    self.stats.rule_counts.get(self.last_rule_id, 0) + 1
                )

            allowance_text = (
                "n/a"
                if allowable_extra_insulin_U is None
                else f"{allowable_extra_insulin_U:.3f} U"
            )

            print(
                f"[UNSAFE | {self.last_rule_id} | "
                f"Patient {self.patient_idx}] "
                f"BG={state.bg:.1f} mg/dL | "
                f"dBG/dt="
                f"{state.bg_rate if state.bg_rate is not None else float('nan'):.3f} "
                f"mg/dL/min | "
                f"IOB_excess={state.iob_excess:.3f} U | "
                f"dIOB/dt="
                f"{state.diob_dt if state.diob_dt is not None else float('nan'):.4f} "
                f"U/min | "
                f"proposed={state.proposed_insulin:.3f} mU/min | "
                f"proposed_excess={state.proposed_excess:.3f} mU/min | "
                f"IOB_allowance={allowance_text}"
            )

        else:
            self.stats.safe_count += 1

        # Regelmäßige Zustandsausgabe für Debugging
        if self.stats.calls % self.print_every == 0:
            bg_rate_text = (
                "n/a"
                if state.bg_rate is None
                else f"{state.bg_rate:.3f}"
            )

            diob_text = (
                "n/a"
                if state.diob_dt is None
                else f"{state.diob_dt:.4f}"
            )

            print(
                f"[STATE | Patient {self.patient_idx}] "
                f"sample={sample} | "
                f"BG={state.bg:.1f} mg/dL | "
                f"dBG/dt={bg_rate_text} mg/dL/min | "
                f"IOB_excess={state.iob_excess:.3f} U | "
                f"dIOB/dt={diob_text} U/min | "
                f"proposed={state.proposed_insulin:.1f} mU/min | "
                f"proposed_excess={state.proposed_excess:.1f} mU/min | "
                f"decision={decision.value}"
            )

        # Noch keine aktive Mitigation.
        return state.proposed_insulin

    # ------------------------------------------------------------------
    # Statistik
    # ------------------------------------------------------------------

    def print_summary(self):
        """Gibt eine kurze Zusammenfassung der Safety-Bewertung aus."""

        print()
        print("========== Safety Wrapper Summary ==========")
        print(f"Patient:            {self.patient_idx}")
        print(f"Wrapper-Aufrufe:    {self.stats.calls}")
        print(f"SAFE:               {self.stats.safe_count}")
        print(f"UNSAFE:             {self.stats.unsafe_count}")
        print(
            f"Unsafe-Rate:        "
            f"{self.stats.unsafe_rate * 100:.2f} %"
        )

        for rule_id, count in self.stats.rule_counts.items():
            print(f"{rule_id}: {count}")

        print(f"Mittlerer BG:       {self.stats.mean_bg:.2f} mg/dL")
        print(
            f"Mittlere Proposed:  "
            f"{self.stats.mean_proposed_insulin:.3f} mU/min"
        )
        print("============================================")
        print()