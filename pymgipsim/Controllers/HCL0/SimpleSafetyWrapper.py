from collections import deque
from dataclasses import dataclass
from enum import Enum


@dataclass
class WrapperStats:
    calls: int = 0
    allowed_count: int = 0
    suppressed_count: int = 0
    bg_sum: float = 0.0
    proposed_insulin_sum: float = 0.0

    @property
    def mean_bg(self):
        return self.bg_sum / self.calls if self.calls else 0.0

    @property
    def mean_proposed_insulin(self):
        return (
            self.proposed_insulin_sum / self.calls
            if self.calls else 0.0
        )

    @property
    def intervention_rate(self):
        """
        Anteil der Wrapper-Aufrufe, bei denen SUPRESS ausgelöst wurde
        """
        return (
            self.suppressed_count / self.calls
            if self.calls else 0.0
        )


@dataclass
class WrapperState:
    """
    Repräsentiert die Eingangsgrößen der späteren W0-Variante.

    W0 verwendet:
    - aktuellen Blutzucker
    - Änderungsrate des Blutzuckers
    - geschätztes Insulin on Board (IOB)
    - Änderungsrate des IOB
    - vom AID-Controller vorgeschlagene Insulinrate
    """

    bg: float
    bg_rate: float | None
    iob: float
    diob_dt: float | None
    proposed_insulin: float


class SafetyDecision(Enum):
    """
    Mögliche Entscheidungen des Safety Wrappers.

    Aktuell wird nur ALLOW verwendet.
    CLAMP und SUPPRESS werden später implementiert.
    """

    ALLOW = "ALLOW"
    WOULD_SUPPRESS = "WOULD_SUPPRESS"
    CLAMP = "CLAMP"
    SUPPRESS = "SUPPRESS"


class SimpleSafetyWrapper:
    """
    Einfacher Runtime-Safety-Wrapper für erste Integrationstests.

    Der Wrapper verändert aktuell KEINE Insulinentscheidung.

    Aufgaben dieser Version:
    1. Aufrufe zählen
    2. BG und BG-Änderungsrate beobachten
    3. tatsächlich abgegebenes Insulin speichern
    4. daraus ein einfaches IOB schätzen
    5. dIOB/dt berechnen
    6. einen strukturierten W0-Zustand erzeugen

    WICHTIG:
    Das aktuelle IOB-Modell verwendet einen einfachen linearen Abfall
    über 6 Stunden. Dies ist zunächst nur ein technisches Modell für
    die Entwicklung und muss vor der wissenschaftlichen Evaluation
    noch literaturbasiert überprüft bzw. ersetzt werden.
    """

    def __init__(
        self,
        bg_high_threshold=180.0,
        patient_idx=0,
        print_every=12,
        intervention_enabled=True
    ):
        # Schwellenwert wird momentan nur für die Statistik verwendet.
        self.bg_high_threshold = bg_high_threshold

        # Index des Patienten für Konsolenausgaben.
        self.patient_idx = patient_idx

        # Nur jeden n-ten Wrapper-Aufruf ausgeben.
        self.print_every = max(1, int(print_every))

        # Schalter für Safety-Wrapper (Eingreifen ja/nein)
        self.intervention_enabled = intervention_enabled

        # Allgemeine Wrapper-Statistiken.
        self.stats = WrapperStats()

        # Enum der letzten Safety-Entscheidung
        self.last_decision = None

        # Toleranzgrenze für Insulin
        self.insulin_epsilon = 0.001

        # TODO Bachelorarbeit:
        # IOB-Schwelle systematisch aus Literatur / patientenspezifischen
        # Daten ableiten. Zhou et al. lernen diese Schwelle datengetrieben.
        #
        # PoC: vorläufige Schwelle für Patient 0, abgeleitet aus
        # ca. 3 Stunden nomineller Basalversorgung.
        self.iob_high_threshold = 3.4

        # Speichert die tatsächlich abgegebenen Insulinmengen.
        #
        # 72 Einträge * 5 Minuten = 360 Minuten = 6 Stunden.
        #
        # Jeder Eintrag enthält Insulin in Units (U),
        # NICHT die Insulinrate in mU/min.
        self.delivered_insulin_history = deque(maxlen=72)

        # Wird benötigt, um dIOB/dt zu berechnen.
        self.previous_iob = None

        # Optional praktisch für spätere Auswertung/debugging:
        # letzter berechneter W0-Zustand.
        self.last_state = None

    # ------------------------------------------------------------------
    # Insulinhistorie
    # ------------------------------------------------------------------

    def record_delivery(
        self,
        insulin_rate_mU_min,
        interval_minutes=5
    ):
        """
        Speichert die tatsächlich abgegebene Insulinmenge.

        Parameter
        ---------
        insulin_rate_mU_min:
            Insulinrate in mU/min.

        interval_minutes:
            Dauer, für die diese Insulinrate abgegeben wird.
            In unserem HCL0 normalerweise 5 Minuten.

        Beispiel:
            16 mU/min * 5 min = 80 mU = 0.08 U
        """

        # Insulinrate -> abgegebene Insulinmenge in mU.
        insulin_mU = (
            float(insulin_rate_mU_min)
            * interval_minutes
        )

        # mU -> U.
        insulin_U = insulin_mU / 1000.0

        # Tatsächlich abgegebene Menge speichern.
        self.delivered_insulin_history.append(insulin_U)

    # ------------------------------------------------------------------
    # IOB
    # ------------------------------------------------------------------

    def estimate_iob(
        self,
        interval_minutes=5,
        action_duration_minutes=360
    ):
        """
        Schätzt das aktuell aktive Insulin (IOB).

        Momentan wird ein einfaches lineares Modell verwendet:

            neue Dosis -> 100 % aktiv
            ...
            nach 6 Stunden -> 0 % aktiv

        Eine 3 Stunden alte Dosis zählt bei einer Wirkdauer
        von 6 Stunden beispielsweise noch zu 50 %.

        Rückgabewert:
            geschätztes IOB in Units (U)
        """

        iob = 0.0

        # deque -> Liste, damit wir sie rückwärts durchlaufen können.
        history = list(self.delivered_insulin_history)

        # Neueste Dosis zuerst.
        for index, dose_u in enumerate(reversed(history)):

            # Alter dieser Dosis.
            age_minutes = index * interval_minutes

            # Anteil, der laut einfachem linearem Modell
            # noch aktiv ist.
            remaining_fraction = max(
                0.0,
                1.0 - (
                    age_minutes
                    / action_duration_minutes
                )
            )

            # Aktiven Anteil der Dosis zum IOB addieren.
            iob += dose_u * remaining_fraction

        return iob

    def estimate_diob_dt(
        self,
        current_iob,
        interval_minutes=5
    ):
        """
        Berechnet die Änderungsrate des IOB.

        Formel:

            dIOB/dt =
                (aktuelles IOB - vorheriges IOB)
                / Zeitintervall

        Einheit:
            U/min

        Beim ersten Aufruf existiert noch kein vorheriger Wert.
        Deshalb wird None zurückgegeben.
        """

        if self.previous_iob is None:
            diob_dt = None

        else:
            diob_dt = (
                current_iob
                - self.previous_iob
            ) / interval_minutes

        # Aktuelles IOB für den nächsten Kontrollschritt speichern.
        self.previous_iob = current_iob

        return diob_dt

    # ------------------------------------------------------------------
    # W0-Zustand
    # ------------------------------------------------------------------

    def build_state(
        self,
        bg,
        bg_rate,
        proposed_insulin,
        interval_minutes=5
    ):
        """
        Erstellt den vollständigen Zustand für W0.

        Der Zustand wird VOR der aktuellen Insulinabgabe erzeugt.

        Das bedeutet:
        Das aktuelle IOB basiert ausschließlich auf bereits
        tatsächlich abgegebenem Insulin und nicht auf dem
        gerade erst vorgeschlagenen Insulin.

        Das entspricht der geplanten Wrapper-Architektur:

            Controller
                |
                v
            proposed insulin
                |
                v
            Safety Wrapper
                |
                v
            tatsächlich abgegebenes Insulin
        """

        # Aktuelles IOB aus bisher abgegebenem Insulin bestimmen.
        iob = self.estimate_iob(
            interval_minutes=interval_minutes
        )

        # Änderung des IOB bestimmen.
        diob_dt = self.estimate_diob_dt(
            current_iob=iob,
            interval_minutes=interval_minutes
        )

        state = WrapperState(
            bg=float(bg),
            bg_rate=(
                None
                if bg_rate is None
                else float(bg_rate)
            ),
            iob=float(iob),
            diob_dt=(
                None
                if diob_dt is None
                else float(diob_dt)
            ),
            proposed_insulin=float(proposed_insulin)
        )

        self.last_state = state

        return state

    # ------------------------------------------------------------------
    # Runtime-Safety-Entscheidung
    # ------------------------------------------------------------------

    def evaluate(
        self,
        bg,
        proposed_insulin,
        bg_rate=None,
        sample=None,
        interval_minutes=5
    ):
        """
        Wird bei jedem Kontrollschritt vom VanillaMPC aufgerufen.

        Aktuell:
            - W0-Zustand erzeugen
            - Statistiken aktualisieren
            - Zustand ausgeben
            - vorgeschlagene Insulinrate unverändert zurückgeben

        Später wird genau hier die eigentliche Safety-Entscheidung
        implementiert, z. B.:

            ALLOW
            CLAMP
            SUPPRESS
        """

        # --------------------------------------------------------------
        # W0-Zustand erzeugen
        # --------------------------------------------------------------

        state = self.build_state(
            bg=bg,
            bg_rate=bg_rate,
            proposed_insulin=proposed_insulin,
            interval_minutes=interval_minutes
        )

        # --------------------------------------------------------------
        # Safety-Entscheidung
        # --------------------------------------------------------------

        decision = self.decide(state)
        self.last_decision = decision

        if decision == SafetyDecision.SUPPRESS:
            self.stats.suppressed_count += 1
        else:
            self.stats.allowed_count += 1

        # --------------------------------------------------------------
        # Statistik aktualisieren
        # --------------------------------------------------------------

        self.stats.calls += 1
        self.stats.bg_sum += state.bg
        self.stats.proposed_insulin_sum += (
            state.proposed_insulin
        )

        # --------------------------------------------------------------
        # Konsolenausgabe
        # --------------------------------------------------------------

        if self.stats.calls % self.print_every == 0:

            sample_text = (
                "?"
                if sample is None
                else str(sample)
            )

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

            total_history = sum(self.delivered_insulin_history)

            print(
                f"[W0 State | Patient {self.patient_idx}] "
                f"sample={sample_text} | "
                f"call={self.stats.calls} | "
                f"BG={state.bg:.1f} mg/dL | "
                f"dBG/dt={bg_rate_text} mg/dL/min | "
            )
            print(
                f"6h_total={total_history:.3f} U | "
                f"IOB={state.iob:.3f} U | "
                f"dIOB/dt={diob_text} U/min | "
                f"IOB_high={state.iob > self.iob_high_threshold} | "
                f"proposed={state.proposed_insulin:.3f} mU/min | "
                f"decision={decision.value}"
            )

        # --------------------------------------------------------------
        # TODO Safety Intervention PoC erledigt
        # --------------------------------------------------------------
        #
        # Der Controller-Vorschlag wird ggf. verändert und bei Supress kein Insulin gegeben!
        #
        if (self.intervention_enabled and decision == SafetyDecision.SUPPRESS):
            safe_insulin = 0.0
        else:
            safe_insulin = state.proposed_insulin

        #============================================
        #=== Konsolenausgabe abhängig von Schalter ==
        #============================================
        if decision == SafetyDecision.SUPPRESS:
            if self.intervention_enabled:
                print(
                    f"[SAFETY INTERVENTION | Patient {self.patient_idx}] "
                    f"proposed={state.proposed_insulin:.3f} mU/min -> "
                    f"safe={safe_insulin:.3f} mU/min"
                )
            else:
                print(
                    f"[SAFETY OBSERVATION | Patient {self.patient_idx}] "
                    f"would suppress {state.proposed_insulin:.3f} mU/min"
                )

        return safe_insulin

    def decide(self, state):
        """
        Bewertet einen WrapperState und liefert eine SafetyDecision.

        TODO Bachelorarbeit:
        Schwellenwerte und Regeln systematisch aus Literatur /
        experimentellen Daten ableiten und validieren.
        """

        if (
            state.bg < 90.0
            and state.bg_rate is not None
            and state.bg_rate < 0.0
            and state.iob > self.iob_high_threshold
            and state.proposed_insulin > self.insulin_epsilon
        ):
            return SafetyDecision.SUPPRESS

        return SafetyDecision.ALLOW
    # ------------------------------------------------------------------
    # Statistik
    # ------------------------------------------------------------------

    def print_summary(self):
        """
        Gibt eine kurze Zusammenfassung der Simulation aus.
        """

        print()
        print("========== Safety Wrapper Summary ==========")
        print(f"Patient:              {self.patient_idx}")
        print(f"Wrapper-Aufrufe:      {self.stats.calls}")
        print(f"ALLOW:                {self.stats.allowed_count}")
        print(f"SUPPRESS:             {self.stats.suppressed_count}")
        print(
            f"Interventionsrate:    "
            f"{self.stats.intervention_rate * 100:.2f} %"
        )
        print(
            f"Mittlerer BG:         "
            f"{self.stats.mean_bg:.2f} mg/dL"
        )
        print(
            f"Mittlere Proposed:    "
            f"{self.stats.mean_proposed_insulin:.3f} mU/min"
        )
        print("============================================")
        print()

    def test_safety_rule(self):
        """
        Temporärer PoC-Test für die W0-Entscheidungslogik.

        TODO Bachelorarbeit:
        Durch reproduzierbare Fault-Injection-Szenarien im Simulator ersetzen.
        """

        test_state = WrapperState(
            bg=80.0,
            bg_rate=-0.5,
            iob=6.0,
            diob_dt=-0.03,
            proposed_insulin=20.0
        )

        decision = self.decide(test_state)

        print(
            "[W0 TEST] "
            f"BG={test_state.bg:.1f} | "
            f"dBG/dt={test_state.bg_rate:.2f} | "
            f"IOB={test_state.iob:.2f} | "
            f"proposed={test_state.proposed_insulin:.2f} | "
            f"decision={decision.value}"
        )

        return decision