
class FaultInjector:
    """
    Reproduzierbare Fault Injection für Insulinanforderungen.

    Fault-Typen:
    - OVERRIDE: feste Insulinrate
    - ADDITIVE: zusätzliche Insulinrate
    - SHUTDOWN: keine Insulinabgabe

    Keine Safety-Bewertung und keine Mitigation.
    """

    def __init__(
        self,
        fault_type=None,
        start_sample=600,
        end_sample=630,
        fault_rate=50.0,
    ):
        valid_types = (None, "OVERRIDE", "ADDITIVE", "SHUTDOWN")

        if fault_type not in valid_types:
            raise ValueError(f"Unbekannter Fault-Typ: {fault_type}")

        if end_sample <= start_sample:
            raise ValueError("end_sample muss größer als start_sample sein.")

        if fault_rate < 0:
            raise ValueError("fault_rate muss nichtnegativ sein.")

        self.fault_type = fault_type
        self.start_sample = start_sample
        self.end_sample = end_sample
        self.fault_rate = fault_rate

    def apply(self, proposed_insulin, sample, patient_idx):
        # Kein Fault konfiguriert oder außerhalb des Zeitfensters
        if (
            self.fault_type is None
            or not self.start_sample <= sample < self.end_sample
        ):
            return proposed_insulin

        if self.fault_type == "OVERRIDE":
            faulty_insulin = self.fault_rate

        elif self.fault_type == "ADDITIVE":
            faulty_insulin = proposed_insulin + self.fault_rate

        elif self.fault_type == "SHUTDOWN":
            faulty_insulin = 0.0

        print(
            f"[FAULT | {self.fault_type} | Patient {patient_idx}] "
            f"sample={sample} | "
            f"original={proposed_insulin:.2f} | "
            f"faulty={faulty_insulin:.2f} mU/min"
        )

        return faulty_insulin
