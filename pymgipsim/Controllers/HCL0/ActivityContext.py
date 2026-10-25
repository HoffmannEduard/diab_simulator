
import math
import numpy as np


class ActivityContext:
    """
    Erkennt laufende und kürzlich beendete körperliche Aktivität
    anhand der relativen Herzfrequenzreserve.

    Keine Insulindosierung und keine Safety-Entscheidungen.
    """

    # Vorläufige experimentelle Parameter
    HRR_THRESHOLD = 0.40
    MIN_ACTIVITY_DURATION_MIN = 10.0
    RECOVERY_WINDOW_MIN = 60.0

    INACTIVE = "INACTIVE"
    ACTIVE = "ACTIVE"
    RECOVERY = "RECOVERY"

    def __init__(
        self,
        heart_rate_signal,
        HRrest,
        HRmax,
        sampling_time_min=1.0,
        start_time_min=0.0,
    ):
        self.heart_rate_signal = np.asarray(
            heart_rate_signal, dtype=float
        ).reshape(-1)

        self.HRrest = float(HRrest)
        self.HRmax = float(HRmax)
        self.sampling_time_min = float(sampling_time_min)
        self.start_time_min = float(start_time_min)

        if not self.HRmax > self.HRrest:
            raise ValueError("HRmax muss groesser als HRrest sein.")

        if self.sampling_time_min <= 0:
            raise ValueError("Sampling-Time muss positiv sein.")

        # Aktueller Aktivitaetskontext
        self.state = self.INACTIVE
        self.heart_rate_bpm = None
        self.hrr_relative = 0.0

        # Zeitliche Zustandsverwaltung
        self.elevated_duration_min = 0.0
        self.last_activity_end_min = None
        self.last_update_time = None

    def _get_heart_rate(self, current_time_min):
        """
        Liest ausschliesslich den Signalwert zum aktuellen
        Simulationszeitpunkt.
        """
        index_float = (
            (current_time_min - self.start_time_min)
            / self.sampling_time_min
        )

        index = int(round(index_float))

        if not math.isclose(index_float, index, abs_tol=1e-6):
            raise ValueError(
                "Zeitpunkt liegt nicht auf dem Signalraster."
            )

        if not 0 <= index < len(self.heart_rate_signal):
            raise IndexError(
                "Zeitpunkt ausserhalb des Herzfrequenzsignals."
            )

        return float(self.heart_rate_signal[index])

    def _get_hrr(self, heart_rate_bpm):
        """Berechnet die relative Herzfrequenzreserve."""
        return max(
            0.0,
            min(
                1.0,
                (heart_rate_bpm - self.HRrest)
                / (self.HRmax - self.HRrest),
            ),
        )

    def observe_activity(self, current_time_min):
        """
        Verarbeitet alle noch nicht beruecksichtigten HR-Messwerte
        bis einschliesslich des aktuellen Zeitpunkts.

        Keine zukuenftigen Messwerte.
        """
        now = float(current_time_min)

        if (
            self.last_update_time is not None
            and now < self.last_update_time
        ):
            raise ValueError(
                "ActivityContext kann nicht rueckwaerts "
                "aktualisiert werden."
            )

        if self.last_update_time == now:
            return

        if self.last_update_time is None:
            start_index = 0
        else:
            start_index = (
                int(round(
                    (self.last_update_time - self.start_time_min)
                    / self.sampling_time_min
                )) + 1
            )

        end_index = int(round(
            (now - self.start_time_min)
            / self.sampling_time_min
        ))

        if not 0 <= end_index < len(self.heart_rate_signal):
            raise IndexError("Zeitpunkt ausserhalb des HR-Signals.")

        for index in range(start_index, end_index + 1):
            time_min = (
                self.start_time_min
                + index * self.sampling_time_min
            )

            heart_rate = float(self.heart_rate_signal[index])

            if not math.isfinite(heart_rate):
                raise ValueError("Herzfrequenz muss endlich sein.")

            hrr = self._get_hrr(heart_rate)

            self.heart_rate_bpm = heart_rate
            self.hrr_relative = hrr

            if hrr >= self.HRR_THRESHOLD:
                self.elevated_duration_min += self.sampling_time_min

                if (
                    self.elevated_duration_min
                    >= self.MIN_ACTIVITY_DURATION_MIN
                ):
                    self.state = self.ACTIVE
                    self.last_activity_end_min = None

            else:
                self.elevated_duration_min = 0.0

                if self.state == self.ACTIVE:
                    self.state = self.RECOVERY
                    self.last_activity_end_min = time_min

            if self.state == self.RECOVERY:
                elapsed = time_min - self.last_activity_end_min

                if elapsed >= self.RECOVERY_WINDOW_MIN:
                    self.state = self.INACTIVE
                    self.last_activity_end_min = None

        self.last_update_time = now


    def get_features(self):
        """
        Gibt den aktuellen Aktivitätskontext und zugehörige
        Diagnosemerkmale zurück.

        Enthält den erkannten Aktivitätszustand, die Herzfrequenz,
        die relative Herzfrequenzreserve und gegebenenfalls die
        Zeit seit Ende der Aktivität.

        Es erfolgt keine Safety- oder Insulindosierungsentscheidung.
        """
        minutes_since_end = None

        if self.state == self.RECOVERY:
            minutes_since_end = (
                self.last_update_time
                - self.last_activity_end_min
            )

        return {
            "activity_state": self.state,
            "heart_rate_bpm": self.heart_rate_bpm,
            "hrr_relative": self.hrr_relative,
            "minutes_since_activity_end": minutes_since_end,
        }
