class MealContext:
    """
    Verwaltet die zur Laufzeit bekannt gewordenen
    Mahlzeiten- und Snackereignisse.

    Keine Sicherheitsbewertung und keine Insulindosierung.
    """

    def __init__(self, meal_events=None):
        # Alle geplanten Ereignisse aus dem Simulationsszenario
        self._scheduled_meals = sorted(
            meal_events or [],
            key=lambda event: event[0]
        )

        # Ausschließlich bereits bekannt gewordene Ereignisse
        self.observed_meals = []

        self._next_meal_index = 0

    def observe_meals(self, current_time_min):
        """
        Übernimmt Ereignisse, deren Startzeit erreicht wurde.
        Jedes Ereignis wird genau einmal erfasst.
        """

        while self._next_meal_index < len(self._scheduled_meals):

            event = self._scheduled_meals[self._next_meal_index]

            if event[0] > current_time_min:
                break

            self.observed_meals.append(event)
            self._next_meal_index += 1

    def get_context(self):
        """
        Gibt ausschließlich bereits beobachtete
        Mahlzeitenereignisse zurück.
        """
        return tuple(self.observed_meals)