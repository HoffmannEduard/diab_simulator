"""
SimpleSafetyWrapper.py

Minimaler, passiver Runtime-Wrapper fuer py-mgipsim.
Er veraendert die Insulinabgabe NICHT, sondern beobachtet nur:

- Anzahl der Wrapper-Aufrufe
- aktueller BG
- Anzahl der BG-Ueberschreitungen ueber einem konfigurierbaren Grenzwert
- vorgeschlagene Insulinrate
- Mittelwert der bisher vorgeschlagenen Insulinraten
- optional: BG-Aenderungsrate

Gedacht als erster Smoke Test fuer eine spaetere Safety-Wrapper-Implementierung.
"""

from dataclasses import dataclass


@dataclass
class WrapperStats:
    calls: int = 0
    bg_high_count: int = 0
    bg_sum: float = 0.0
    proposed_insulin_sum: float = 0.0

    @property
    def mean_bg(self) -> float:
        return self.bg_sum / self.calls if self.calls else 0.0

    @property
    def mean_proposed_insulin(self) -> float:
        return self.proposed_insulin_sum / self.calls if self.calls else 0.0


class SimpleSafetyWrapper:
    """
    Passiver Runtime-Wrapper.

    Der Wrapper gibt die vorgeschlagene Insulinrate unveraendert zurueck.
    Damit kann zuerst getestet werden, ob die Einbindung in den
    Closed-Loop korrekt funktioniert.
    """

    def __init__(
        self,
        bg_high_threshold: float = 180.0,
        patient_idx: int = 0,
        print_every: int = 1,
    ):
        self.bg_high_threshold = bg_high_threshold
        self.patient_idx = patient_idx
        self.print_every = max(1, int(print_every))
        self.stats = WrapperStats()

    def evaluate(
        self,
        bg: float,
        proposed_insulin: float,
        bg_rate: float | None = None,
        sample: int | None = None,
    ) -> float:
        """
        Beobachtet den aktuellen Zustand und gibt proposed_insulin
        unveraendert zurueck.

        Parameters
        ----------
        bg:
            Aktueller CGM/BG-Wert in mg/dL.
        proposed_insulin:
            Vom Controller vorgeschlagene Insulinrate, hier in mU/min.
        bg_rate:
            Optionaler BG-Trend in mg/dL/min.
        sample:
            Optionaler Simulationsindex fuer die Konsolenausgabe.
        """
        self.stats.calls += 1
        self.stats.bg_sum += float(bg)
        self.stats.proposed_insulin_sum += float(proposed_insulin)

        high_bg = bg > self.bg_high_threshold
        if high_bg:
            self.stats.bg_high_count += 1

        if self.stats.calls % self.print_every == 0:
            sample_text = "?" if sample is None else str(sample)
            rate_text = "n/a" if bg_rate is None else f"{bg_rate:.2f} mg/dL/min"

            print(
                f"[SafetyWrapper | Patient {self.patient_idx}] "
                f"sample={sample_text} | "
                f"call={self.stats.calls} | "
                f"BG={bg:.1f} mg/dL | "
                f"dBG/dt={rate_text} | "
                f"proposed={proposed_insulin:.3f} mU/min | "
                f"BG>{self.bg_high_threshold:.0f}: "
                f"{self.stats.bg_high_count}x"
            )

        # PASSIVER TEST:
        # Noch keine Safety-Intervention.
        return proposed_insulin

    def print_summary(self) -> None:
        """Gibt eine kompakte Zusammenfassung aus."""
        print("\n========== Safety Wrapper Summary ==========")
        print(f"Patient:                    {self.patient_idx}")
        print(f"Wrapper-Aufrufe:            {self.stats.calls}")
        print(
            f"BG > {self.bg_high_threshold:.0f} mg/dL:          "
            f"{self.stats.bg_high_count}"
        )
        print(f"Mittlerer BG:               {self.stats.mean_bg:.2f} mg/dL")
        print(
            f"Mittlere vorgeschlagene "
            f"Insulinrate:                "
            f"{self.stats.mean_proposed_insulin:.3f} mU/min"
        )
        print("============================================\n")
