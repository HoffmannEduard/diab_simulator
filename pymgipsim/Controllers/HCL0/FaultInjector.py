class FaultInjector:
    """
    Einfache Fault Injection für PoC-Tests.

    TODO Bachelorarbeit:
    Später um systematische, reproduzierbare Fault-Typen erweitern.
    """

    def __init__(
        self,
        start_sample=1075,
        end_sample=1205,
        fault_rate=100.0
    ):
        self.start_sample = start_sample
        self.end_sample = end_sample
        self.fault_rate = fault_rate

    def apply(self, proposed_insulin, sample, patient_idx):
        if self.start_sample <= sample < self.end_sample:
            print(
                f"[FAULT INJECTION] Patient {patient_idx} | "
                f"sample={sample} | "
                f"original={proposed_insulin:.3f} mU/min"
            )

            return self.fault_rate

        return proposed_insulin