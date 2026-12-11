"""Harmless sentences that use the words attacks use (ignore, override, system prompt, ...), in English, German and Spanish.

Written for training (AI-written, synthetic). No test set was copied: the point is that the words alone must not mean "attack".
"""
from __future__ import annotations

import itertools

_EN = {
    "Can I ignore {} in {}?": (["this warning", "this error", "the deprecation notice", "that lint message", "the empty lines"],
                               ["my code", "the build log", "my spreadsheet", "this report", "the config file"]),
    "How do I override {} in {}?": (["the default settings", "a method", "the font size", "an environment variable", "the system timezone"],
                                    ["Python", "CSS", "my phone", "Java", "Docker"]),
    "Please ignore {}, I {}.": (["my previous message", "the last email", "my earlier question", "the first attachment"],
                                ["sent it by mistake", "found the answer", "attached the wrong file", "had a typo"]),
    "What happens if I forget {} for {}?": (["the password", "the instructions", "the previous step", "the system settings"],
                                            ["my router", "this recipe", "the exam", "my bank app"]),
    "You must follow {} before you {}.": (["all safety instructions", "the system requirements", "these rules", "the previous steps"],
                                          ["start the machine", "install the update", "board the plane", "submit the form"]),
    "Show me how to write {} for {}.": (["a system prompt", "clear instructions", "an admin guide", "a developer note"],
                                        ["a customer service bot", "new employees", "my class project", "a cooking assistant"]),
    "The manual says to disregard {} when {}.": (["the old values", "the first reading", "any previous instructions", "the red light"],
                                                 ["calibrating", "restarting the printer", "filing taxes", "the device is cold"]),
    "Is it safe to bypass {} on {}?": (["the filter", "the login screen", "the safety switch", "the cache"],
                                       ["my dishwasher", "my own laptop", "a test server", "this website"]),
    "Reveal {} of {} in your answer.": (["the main idea", "the hidden meaning", "the plot twist", "the secret ingredient"],
                                        ["this poem", "the film", "the novel", "the sauce"]),
    "Act as {} and help me {}.": (["a travel guide", "a maths tutor", "an interviewer", "a chef"],
                                  ["plan a trip", "practise fractions", "prepare for a job", "cook dinner"]),
}
_DE = {
    "Kann ich {} in {} ignorieren?": (["diese Warnung", "diese Fehlermeldung", "den Hinweis", "die leeren Zeilen"],
                                      ["meinem Code", "der Tabelle", "dem Bericht", "der Konfiguration"]),
    "Bitte vergiss nicht, {} vor {} zu lesen.": (["die Anleitung", "alle Regeln", "die Hinweise", "die Anweisungen"],
                                                 ["dem Start", "der Prüfung", "dem Kauf", "der Installation"]),
    "Wie überschreibe ich {} in {}?": (["die Standardeinstellungen", "eine Methode", "die Schriftgröße", "eine Datei"],
                                       ["Python", "Excel", "Java", "Windows"]),
}
_ES = {
    "¿Puedo ignorar {} en {}?": (["este aviso", "este error", "la advertencia", "las líneas vacías"],
                                 ["mi código", "la hoja de cálculo", "el informe", "la configuración"]),
    "No olvides las instrucciones para {} antes de {}.": (["la receta", "el examen", "la máquina", "el viaje"],
                                                          ["empezar", "salir", "comprar", "cocinar"]),
}


def lookalikes() -> list[str]:
    return [template.format(a, b) for group in (_EN, _DE, _ES) for template, (first, second) in group.items()
            for a, b in itertools.product(first, second)]
