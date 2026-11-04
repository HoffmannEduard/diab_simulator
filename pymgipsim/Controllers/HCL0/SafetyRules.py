import numpy as np


class CombinedSafetyRules:
    """
    Regelbasierte Safety-Bewertung für einen AID-Controller.

    Berücksichtigt Glukose- und Insulinmerkmale sowie
    Mahlzeiten- und Aktivitätskontext.

    Die Bewertung erfolgt in zwei getrennten Schritten:
    1. Klassifikation des physiologischen Safety States.
    2. Bewertung der vorgeschlagenen Insulinaktion
    im jeweiligen Sicherheitskontext.

    Die Klasse erkennt unsichere Controlleranforderungen,
    berechnet jedoch keine endgültige Insulinabgabe.
    Die Mitigation erfolgt im SimpleSafetyWrapper.
    """

    # Numerische Toleranz
    INSULIN_EPS = 1e-4 # mU/min
    # Mindestbetrag eines relevanten BG-Trends
    BG_RATE_EPS = 0.1  # mg/dL/min
    # Mindestbetrag eines relevanten IOB-Trends
    IOB_RATE_EPS = 1e-4  # U/min

    # Physiologische Zustände
    STATE_NORMAL = "NORMAL"
    STATE_UNKNOWN = "UNKNOWN"
    STATE_UNCLASSIFIED = "UNCLASSIFIED"

    STATE_HYPO_WARNING = "HYPO_WARNING"
    STATE_HYPO_WARNING_ACCUMULATING = "HYPO_WARNING_ACCUMULATING"
    STATE_HYPO_CRITICAL = "HYPO_CRITICAL"
    STATE_HYPO_RECOVERING = "HYPO_RECOVERING"

    STATE_HYPER_WARNING = "HYPER_WARNING"
    STATE_HYPER_WARNING_MEAL = "HYPER_WARNING_MEAL"
    STATE_HYPER_CRITICAL = "HYPER_CRITICAL"
    STATE_HYPER_RECOVERING = "HYPER_RECOVERING"

    STATE_ACTIVITY_WARNING = "ACTIVITY_WARNING"
    STATE_ACTIVITY_RECOVERY_WARNING = "ACTIVITY_RECOVERY_WARNING"

    # Bewertung der vorgeschlagenen Aktion
    ACTION_SAFE = "SAFE_ACTION"
    ACTION_UNSAFE_OVERDELIVERY = "UNSAFE_OVERDELIVERY"
    ACTION_UNSAFE_UNDERDELIVERY = "UNSAFE_UNDERDELIVERY"

    HYPO_PROJECTION_MINUTES = 30.0
    HYPO_PROJECTION_THRESHOLD = 90.0  # mg/dL, experimentell

    def __init__(
        self,
        bg_target=110.0,
        bg_low_threshold=70.0,
        bg_high_threshold=180.0,
        max_insulin_rate_mU_min=None,
        safety_bg_reference=70.0,
        correction_factor=None,
        basal_rate_U_hr=None,
    ):
        self.bg_target = float(bg_target)
        self.bg_low_threshold = float(bg_low_threshold)
        self.bg_high_threshold = float(bg_high_threshold)
        self.max_insulin_rate_mU_min=max_insulin_rate_mU_min
        self.safety_bg_reference = float(safety_bg_reference)
        self.correction_factor = (
            None if correction_factor is None
            else float(correction_factor)
        )
        self.basal_rate_U_hr = (
            None if basal_rate_U_hr is None
            else float(basal_rate_U_hr)
        )

        if not (
            self.bg_low_threshold
            <= self.safety_bg_reference
            < self.bg_target
        ):
            raise ValueError(
                "Es muss gelten: BG_low <= Safety-Referenz < BG_target."
            )

        if self.correction_factor is None or self.correction_factor <= 0:
            raise ValueError("correction_factor muss positiv sein.")

        if self.basal_rate_U_hr is None or self.basal_rate_U_hr < 0:
            raise ValueError("basal_rate_U_hr muss positiv sein.")

    
    @staticmethod
    def _valid(value):
        if value is None:
            return False
        try:
            return bool(np.isfinite(value))
        except (TypeError, ValueError):
            return False

    # ---- DIMENSIONS ----
    def classify_features(self, state):
        """Klassifiziert die vier Zustandsdimensionen unabhängig."""

        bg = state.bg
        bg_rate = state.bg_rate
        iob_excess = state.iob_excess
        iob_rate = state.diob_dt

        # 1. BG-Bereich
        if not self._valid(bg):
            bg_level = "UNKNOWN"
        elif bg < self.bg_low_threshold:
            bg_level = "LOW"
        elif bg < self.bg_target:
            bg_level = "BELOW_TARGET"
        elif bg == self.bg_target:
            bg_level = "TARGET"
        elif bg <= self.bg_high_threshold:
            bg_level = "ABOVE_TARGET"
        else:
            bg_level = "HIGH"

        # 2. BG-Trend
        if not self._valid(bg_rate):
            bg_trend = "UNKNOWN"
        elif bg_rate < -self.BG_RATE_EPS:
            bg_trend = "FALLING"
        elif bg_rate > self.BG_RATE_EPS:
            bg_trend = "RISING"
        else:
            bg_trend = "STABLE"

        # 3. IOBexcess relativ zum basalen Gleichgewicht
        if not self._valid(iob_excess):
            iob_level = "UNKNOWN"
        elif iob_excess > 0.0:
            iob_level = "POSITIVE"
        elif iob_excess < 0.0:
            iob_level = "NEGATIVE"
        else:
            iob_level = "NEUTRAL"

        # 4. IOB-Änderungsrate
        if not self._valid(iob_rate):
            iob_trend = "UNKNOWN"
        elif iob_rate > self.IOB_RATE_EPS:
            iob_trend = "INCREASING"
        elif iob_rate < -self.IOB_RATE_EPS:
            iob_trend = "DECREASING"
        else:
            iob_trend = "STABLE"

        # Lineare BG-Projektion (Lops et al.)
        if self._valid(bg) and self._valid(bg_rate):
            projected_bg = (
                bg + self.HYPO_PROJECTION_MINUTES * bg_rate
            )
        else:
            projected_bg = None

        return {
            "bg_level": bg_level,
            "bg_trend": bg_trend,
            "iob_level": iob_level,
            "iob_trend": iob_trend,
            "projected_bg": projected_bg,
        }

    # ---- STATE ----
    def assess_state(self, state):
        features = self.classify_features(state)
        """
        Bestimmt den physiologischen Safety State.

        Berücksichtigt BG-Bereich und -Trend, IOB-Merkmale,
        Glukoseabsorption sowie körperliche Aktivität.

        Die Regeln sind nach Priorität geordnet.
        Der erste zutreffende Zustand wird zurückgegeben.

        Die vorgeschlagene Insulinrate wird hier nicht bewertet.
        """

        # Für Debugging und spätere Auswertung
        self.last_features = features.copy()

        bg = features["bg_level"]
        trend = features["bg_trend"]
        iob = features["iob_level"]
        iob_trend = features["iob_trend"]
        projected_bg = features["projected_bg"]

        # Grundlegende BG-Prüfung
        if bg == "UNKNOWN":
            return self.STATE_UNKNOWN

        # 1. Hypoglykämischer Bereich
        if bg == "LOW":
            if trend == "RISING":
                return self.STATE_HYPO_RECOVERING

            return self.STATE_HYPO_CRITICAL

        # 2. Hyperglykämischer Bereich
        if bg == "HIGH":
            if trend == "FALLING":
                return self.STATE_HYPER_RECOVERING

            return self.STATE_HYPER_CRITICAL

        # 3. Hypoglykämie-Warnungen
        # 3a. Fallender BG bei zunehmendem IOB
        accumulating = (
            trend == "FALLING"
            and iob == "POSITIVE"
            and iob_trend == "INCREASING"
        )
        if accumulating:
            return self.STATE_HYPO_WARNING_ACCUMULATING

        # 3b. Prädiktive Hypoglykämie
        predictive_hypo = (
            bg == "BELOW_TARGET"
            and trend == "FALLING"
            and projected_bg is not None
            and projected_bg < self.HYPO_PROJECTION_THRESHOLD
        )
        if predictive_hypo:
            return self.STATE_HYPO_WARNING

        # 3c. Aktivitätsabhängige Hypoglykämie-Warnung
        activity_risk = self.assess_activity_risk(state)
        if activity_risk:
            if state.activity_state == "ACTIVE":
                return self.STATE_ACTIVITY_WARNING

            return self.STATE_ACTIVITY_RECOVERY_WARNING

        # 4. Mahlzeitenabhängige Hyperglykämie-Warnung
        # Hat Vorrang vor der allgemeinen Hyper-Warnung.
        meal_hyper = (
            bg == "ABOVE_TARGET"
            and self._valid(state.bg_rate)
            and state.bg_rate > 0.0
            and self._valid(state.glucose_appearance_mmol_min)
            and state.glucose_appearance_mmol_min > 0.0
            and self._valid(state.d_glucose_appearance_dt_mmol_min2)
            and state.d_glucose_appearance_dt_mmol_min2 > 0.0
        )
        if meal_hyper:
            return self.STATE_HYPER_WARNING_MEAL

        # 5. Allgemeine Hyperglykämie-Warnung
        general_hyper = (
            bg == "ABOVE_TARGET"
            and trend == "RISING"
        )

        if general_hyper:
            if iob == "UNKNOWN":
                return self.STATE_UNKNOWN

            if iob in ("NEGATIVE", "NEUTRAL"):
                return self.STATE_HYPER_WARNING

        return self.STATE_NORMAL

    def assess_meal_budget_risk(self, state):
        """
        Erkennt ein Überdosierungsrisiko bei überschrittenem
        Mahlzeiten-Insulinbudget.

        Ein Risiko liegt vor, wenn das Budget überschritten ist,
        der BG relevant fällt und positiver IOB-Exzess vorliegt.

        Die Methode bewertet den Kontext, ohne selbst
        die Insulinrate zu verändern.
        """

        return (
            bool(state.meal_budget_exceeded)
            and self._valid(state.bg_rate)
            and state.bg_rate < -self.BG_RATE_EPS
            and self._valid(state.iob_excess)
            and state.iob_excess > 0.0
        )

    def assess_activity_risk(self, state):
        """
        Erkennt ein zusätzliches Hypoglykämierisiko während
        oder nach körperlicher Aktivität.

        Voraussetzungen sind ein aktiver Activity- oder
        Recovery-Kontext, ein fallender BG und ein positiver
        IOB-Exzess.

        Die Methode trifft keine Entscheidung über die
        abzugebende Insulinrate.
        """
        return (
            state.activity_state in ("ACTIVE", "RECOVERY")
            and self._valid(state.bg_rate)
            and state.bg_rate < -self.BG_RATE_EPS
            and self._valid(state.iob_excess)
            and state.iob_excess > 0.0
        )

    # ---- ACTION ----
    def calculate_correction_budget(self, state):
        """
        Berechnet das verbleibende IOB-begrenzte Korrekturbudget
        in Insulineinheiten (U).

        Der rechnerische Korrekturbedarf ergibt sich aus der
        Abweichung vom BG-Zielwert und dem Korrekturfaktor.
        Positiver IOB-Exzess wird davon abgezogen.

        Das Ergebnis wird auf nichtnegative Werte begrenzt.
        """

        if not (
            self._valid(state.bg)
            and self._valid(state.iob_excess)
        ):
            raise ValueError(
                "BG und IOB-Exzess müssen gültig sein."
            )

        # 1. Rechnerischer Korrekturbedarf [U]
        correction_need_U = max(
            (state.bg - self.bg_target)
            / self.correction_factor,
            0.0,
        )

        # 2. Positiver Depotüberschuss [U]
        available_iob_U = max(
            state.iob_excess,
            0.0,
        )

        # 3. Verbleibendes Korrekturbudget [U]
        return max(
            correction_need_U - available_iob_U,
            0.0,
        )

    def assess_action_old(self, state, safety_state):
        """
        Bewertet die vorgeschlagene Insulinaktion im Safety-Kontext.

        Prüft zunächst technische Grenzen und anschließend
        kontextspezifische Risiken durch Über- oder Unterdosierung.

        Die Bewertung berücksichtigt sowohl den Safety State
        als auch unmittelbar erkennbare Mahlzeiten- und
        Aktivitätsrisiken.

        Gibt SAFE_ACTION, UNSAFE_OVERDELIVERY oder
        UNSAFE_UNDERDELIVERY zurück.

        Die Insulinrate wird nicht verändert.
        """

        proposed = state.proposed_insulin
        proposed_excess = state.proposed_excess

        bg_rate = state.bg_rate
        iob_excess = state.iob_excess

        # 1. Ungültige oder technisch unzulässige Aktion
        if not self._valid(proposed):
            return self.ACTION_UNSAFE_OVERDELIVERY

        if not self._valid(proposed_excess):
            return self.ACTION_UNSAFE_OVERDELIVERY

        if proposed < 0.0:
            return self.ACTION_UNSAFE_OVERDELIVERY

        if (
            self.max_insulin_rate_mU_min is not None
            and proposed > self.max_insulin_rate_mU_min + self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # Aktivität/Recovery: zusätzliche Insulinabgabe über Basal
        if (
            self.assess_activity_risk(state)
            and self._valid(proposed_excess)
            and proposed_excess > self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # Mahlzeitenbudget: zusätzliche Insulinabgabe bei Hypoglykämierisiko
        if (
            self.assess_meal_budget_risk(state)
            and proposed_excess > self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY
   
        # Mahlzeitenkontext: mögliche Unterdosierung
        if safety_state == self.STATE_HYPER_WARNING_MEAL:
            if (
                self._valid(iob_excess)
                and proposed_excess < -self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_UNDERDELIVERY

        # 2. Akuter hypoglykämischer Bereich
        if safety_state in (
            self.STATE_HYPO_CRITICAL,
            self.STATE_HYPO_RECOVERING,
        ):
            if proposed > self.INSULIN_EPS:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 3. Projiziertes Hypo-Risiko
        if safety_state in (
            self.STATE_HYPO_WARNING,
            self.STATE_HYPO_WARNING_ACCUMULATING,
        ):
            if (
                self._valid(proposed_excess)
                and proposed_excess > self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 4. Hyper-Warning: Unterbasal-Anforderung
        if safety_state == self.STATE_HYPER_WARNING:
            if (
                self._valid(proposed_excess)
                and proposed_excess < -self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_UNDERDELIVERY
        
        # 5. Steigende Hyperglykämie bei möglicher Unterdosierung
        if safety_state == self.STATE_HYPER_CRITICAL:

            if (
                self._valid(state.bg)
                and self._valid(bg_rate)
                and self._valid(proposed_excess)
                and self._valid(iob_excess)
                and bg_rate > self.BG_RATE_EPS
                and proposed_excess < -self.INSULIN_EPS
            ):
                correction_budget_U = (
                    self.calculate_correction_budget(state)
                )

                if correction_budget_U > 0.0:
                    return self.ACTION_UNSAFE_UNDERDELIVERY

        return self.ACTION_SAFE


    def assess_action(self, state, safety_state):
        """
        Bewertet die vorgeschlagene Insulinaktion im Safety-Kontext.
        
        Prüft zunächst technische Grenzen und anschließend
        kontextspezifische Risiken durch Über- oder Unterdosierung.
        
        Die Bewertung berücksichtigt sowohl den Safety State
        als auch unmittelbar erkennbare Mahlzeiten- und
        Aktivitätsrisiken.
        
        Gibt SAFE_ACTION, UNSAFE_OVERDELIVERY oder
        UNSAFE_UNDERDELIVERY zurück.
        
        Die Insulinrate wird nicht verändert.
        """

        proposed = state.proposed_insulin
        proposed_excess = state.proposed_excess

        bg_rate = state.bg_rate
        iob_excess = state.iob_excess

        # 1. Technische Plausibilitätsprüfung
        if not self._valid(proposed):
            return self.ACTION_UNSAFE_OVERDELIVERY

        if not self._valid(proposed_excess):
            return self.ACTION_UNSAFE_OVERDELIVERY

        if proposed < 0.0:
            return self.ACTION_UNSAFE_OVERDELIVERY

        if (
            self.max_insulin_rate_mU_min is not None
            and proposed > self.max_insulin_rate_mU_min + self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # 2. Kritische Hypoglykämie
        if safety_state in (
            self.STATE_HYPO_CRITICAL,
            self.STATE_HYPO_RECOVERING,
        ):
            if proposed > self.INSULIN_EPS:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 3. Hypoglykämiewarnungen
        if safety_state in (
            self.STATE_HYPO_WARNING,
            self.STATE_HYPO_WARNING_ACCUMULATING,
        ):
            if (
                self._valid(proposed_excess)
                and proposed_excess > self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 4. Aktivitätsbedingtes Überdosierungsrisiko
        # Unabhängig vom klassifizierten Sicherheitszustand
        if (
            self.assess_activity_risk(state)
            and self._valid(proposed_excess)
            and proposed_excess > self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # 5. Mahlzeitenbudgetbedingtes Überdosierungsrisiko
        # Unabhängig vom klassifizierten Sicherheitszustand
        if (
            self.assess_meal_budget_risk(state)
            and proposed_excess > self.INSULIN_EPS
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # 6. Mahlzeitenbezogene Hyperglykämiewarnung
        if safety_state == self.STATE_HYPER_WARNING_MEAL:
            if (
                self._valid(iob_excess)
                and proposed_excess < -self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_UNDERDELIVERY

        # 7. Allgemeine Hyperglykämiewarnung
        if safety_state == self.STATE_HYPER_WARNING:
            if (
                self._valid(proposed_excess)
                and proposed_excess < -self.INSULIN_EPS
            ):
                return self.ACTION_UNSAFE_UNDERDELIVERY

        # 8. Kritische Hyperglykämie
        if safety_state == self.STATE_HYPER_CRITICAL:
            if (
                self._valid(state.bg)
                and self._valid(bg_rate)
                and self._valid(proposed_excess)
                and self._valid(iob_excess)
                and bg_rate > self.BG_RATE_EPS
                and proposed_excess < -self.INSULIN_EPS
            ):
                correction_budget_U = (
                    self.calculate_correction_budget(state)
                )

                if correction_budget_U > 0.0:
                    return self.ACTION_UNSAFE_UNDERDELIVERY

        return self.ACTION_SAFE


    # ---- ASSESS ----
    def assess(self, state):
        """
        Returns:
            (safety_state, action_assessment)
        """

        safety_state = self.assess_state(state)

        action_assessment = self.assess_action(
            state=state,
            safety_state=safety_state,
        )

        return safety_state, action_assessment
