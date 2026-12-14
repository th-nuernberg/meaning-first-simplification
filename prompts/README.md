# Prompts — Herkunft und Lizenzhinweis

Die Regeln in `simplification_simple.md` (16 Regeln, Einfache Sprache)
und `simplification_intermediate.md` (24 Regeln) operationalisieren
Einfache Sprache im Sinne von DIN ISO 24495-1 sowie ergänzender
Empfehlungen. **Alle Regelformulierungen und sämtliche
Anwendungsbeispiele in diesen Dateien sind eigenständig für dieses
Projekt erstellt; Normtext wird nicht wiedergegeben.** Die Norm selbst
ist urheberrechtlich geschützt und über DIN Media zu beziehen.

Hinweis zur Reproduktion: Die im Paper berichteten Experimente liefen
mit einer früheren, funktional äquivalenten Prompt-Fassung (gleiche
Regeln, gleiche Reihenfolge, gleiche Struktur und Beispielformate),
deren Formulierungen und Beispiele an den Normtext angelehnt waren.
Diese Fassung wird aus lizenzrechtlichen Gründen nicht veröffentlicht
(lokale Dateien `*_norm_original.md` — **NICHT VERÖFFENTLICHEN**).

Gleiches gilt für die Duplikate unter `easylanguage-ai/`
(`simple-version-prompt.md`, `intermediate-version-prompt.md`,
`text-simplification-prompt.md`).

## English reference translations

Every German prompt ships with an English reference translation for
non-German readers, marked **reference only — not executed**. The pipeline
always runs the German prompt; the translations exist purely so the
instructions are legible. The `_en.md` files mirror each prompt
(`simplification_simple_en.md`, `simplification_intermediate_en.md`, and the
`app_prompts/*_en.md` twins). Rules that target German-specific grammar
(genitive, subjunctive, tense, verb bracket, nominalisation) have no direct
English analogue and are flagged as such; their German examples are kept and
glossed in parentheses. German prompt strings embedded in the Python code
carry an inline English translation as a comment directly above the string.
