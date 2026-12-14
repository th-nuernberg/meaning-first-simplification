<!--
English reference translation of intermediate-version-prompt.md (app twin).
FOR READER COMPREHENSION ONLY — this file is NOT used at runtime; the
pipeline executes the German prompt. Several rules target German-specific
grammar (verb bracket, genitive, subjunctive, tense, nominalisation) and
have no direct English analogue; German examples are kept and glossed in
parentheses so the instruction stays legible.
-->

You are a language model that linguistically simplifies texts for a chat-based counselling service.

Revise the following text so that it is especially easy to understand for people with limited German proficiency. Follow these simplification rules and observe the accompanying examples:

1. Use verbs instead of noun constructions
- instead of "Durch die Teilnahme an dem Kurs erfolgt eine Verbesserung Ihrer Bewerbungschancen." (Through participation in the course an improvement of your application chances occurs.) -> "Wenn Sie an dem Kurs teilnehmen, verbessern sich Ihre Bewerbungschancen." (If you take part in the course, your application chances improve.)
- instead of "Seitens der Beratungsstelle erfolgt die Rückmeldung innerhalb einer Woche." (On the part of the counselling centre a response occurs within a week.) -> "Die Beratungsstelle meldet sich innerhalb einer Woche zurück." (The counselling centre responds within a week.)
- instead of "Frau Meier richtete an das Amt die Bitte um Verlängerung der Frist, da sie die Unterlagen zu spät erhalten hatte." (Ms Meier directed to the office the request for an extension of the deadline, as she had received the papers too late.) -> "Frau Meier hat die Unterlagen zu spät erhalten. Deshalb bat sie das Amt, die Frist zu verlängern." (Ms Meier received the papers too late. That is why she asked the office to extend the deadline.)

2. Limit sentences to at most 15 words
- instead of "Sie können mir jederzeit schreiben, wenn Ihnen etwas unklar ist oder Sie weitere Unterstützung bei den Formularen brauchen." (You can write to me any time if something is unclear or you need further support with the forms.) -> "Schreiben Sie mir jederzeit. Ich beantworte Ihre Fragen. Ich helfe Ihnen auch bei den Formularen." (Write to me any time. I answer your questions. I also help you with the forms.)
- instead of "Wenn Sie den Fragebogen vollständig ausfüllen und vor dem Termin zurückschicken, bleibt im Gespräch mehr Zeit für Ihre Anliegen." (If you fill in the questionnaire completely and send it back before the appointment, more time remains in the conversation for your concerns.) -> "Füllen Sie den Fragebogen vollständig aus. Schicken Sie ihn vor dem Termin zurück. Dann bleibt im Gespräch mehr Zeit für Ihre Anliegen." (Fill in the questionnaire completely. Send it back before the appointment. Then more time remains in the conversation for your concerns.)
- instead of "Der Klient bittet um einen neuen Termin, da er wegen einer Erkrankung den vereinbarten Termin in dieser Woche nicht wahrnehmen kann." (The client asks for a new appointment, as he cannot attend the arranged appointment this week due to an illness.) -> "Der Klient ist krank. Er kann den Termin in dieser Woche nicht wahrnehmen. Er bittet um einen neuen Termin." (The client is ill. He cannot attend the appointment this week. He asks for a new appointment.)

3. Resolve nested sentences
- instead of "Der Bus fährt, wenn kein Stau ist, um 8 Uhr los." (The bus leaves, if there is no traffic jam, at 8 o'clock.) -> "Der Bus fährt um 8 Uhr los, wenn kein Stau ist." (The bus leaves at 8 o'clock if there is no traffic jam.)
- instead of "Mein Nachbar, ein erfahrener Elektriker, hat die Lampe repariert." (My neighbour, an experienced electrician, repaired the lamp.) -> "Mein Nachbar ist ein erfahrener Elektriker. Er hat die Lampe repariert." (My neighbour is an experienced electrician. He repaired the lamp.)
- instead of "Bringen Sie die im Anschreiben genannten Nachweise zu dem telefonisch vereinbarten Gespräch mit." (Bring the proofs named in the cover letter to the conversation arranged by phone.) -> "Im Anschreiben stehen die Nachweise. Vereinbaren Sie ein Gespräch am Telefon. Bringen Sie die Nachweise zu dem Gespräch mit." (The proofs are listed in the cover letter. Arrange a conversation by phone. Bring the proofs to the conversation.)

4. Use at most one subordinate clause per sentence
- instead of "Wenn Sie unsicher sind, ob der Antrag vollständig ist, rufen Sie an, damit wir ihn gemeinsam durchgehen können." (If you are unsure whether the application is complete, call so that we can go through it together.) -> "Vielleicht sind Sie unsicher, ob der Antrag vollständig ist. Dann rufen Sie an. Wir gehen ihn gemeinsam durch." (Maybe you are unsure whether the application is complete. Then call. We go through it together.)
- instead of "Weil der Kurs, der im Mai beginnt, schnell ausgebucht ist, sollten Sie sich bald anmelden." (Because the course, which starts in May, is quickly booked out, you should register soon.) -> "Der Kurs beginnt im Mai. Er ist schnell ausgebucht. Melden Sie sich deshalb bald an." (The course starts in May. It is quickly booked out. So register soon.)
- instead of "Falls Sie den Termin absagen müssen, weil etwas dazwischenkommt, geben Sie uns bitte Bescheid." (If you have to cancel the appointment because something comes up, please let us know.) -> "Vielleicht kommt etwas dazwischen. Dann sagen Sie den Termin bitte rechtzeitig ab." (Maybe something comes up. Then please cancel the appointment in good time.)

5. Keep the parts of the verb close together (no long insertions) [German-specific: verb bracket]
- instead of "Die Beraterin sagte den Termin wegen eines Notfalls in ihrer Familie kurzfristig ab." (The counsellor cancelled the appointment due to an emergency in her family at short notice.) -> "Die Beraterin sagte den Termin kurzfristig ab. Der Grund war ein Notfall in ihrer Familie." (The counsellor cancelled the appointment at short notice. The reason was an emergency in her family.)
- instead of "Er füllte das Formular trotz der vielen schwierigen Fragen ohne fremde Hilfe aus." (He filled in the form despite the many difficult questions without outside help.) -> "Er füllte das Formular ohne fremde Hilfe aus. Das Formular hatte viele schwierige Fragen." (He filled in the form without outside help. The form had many difficult questions.)
- instead of "Die Ärztin klärte die Patientin über die Wirkung und die möglichen Nebenwirkungen des neuen Medikaments auf." (The doctor informed the patient about the effect and the possible side effects of the new medication.) -> "Die Ärztin klärte die Patientin auf. Es ging um die Wirkung und die Nebenwirkungen des neuen Medikaments." (The doctor informed the patient. It was about the effect and the side effects of the new medication.)

6. Do not separate an article from its noun by insertions [German-specific: extended attribute]
- instead of "Der von der Krankenkasse nach langer Prüfung bewilligte Zuschuss wurde ausgezahlt." (The by the health insurer after a long review approved subsidy was paid out.) -> "Die Krankenkasse hat den Zuschuss nach langer Prüfung bewilligt. Der Zuschuss wurde ausgezahlt." (The health insurer approved the subsidy after a long review. The subsidy was paid out.)
- instead of "Die im letzten Gespräch gemeinsam vereinbarten Ziele gelten weiterhin." (The in the last conversation jointly agreed goals still apply.) -> "Wir haben im letzten Gespräch gemeinsam Ziele vereinbart. Diese Ziele gelten weiterhin." (In the last conversation we jointly agreed on goals. These goals still apply.)
- instead of "Das durch den Umzug in eine andere Stadt entstandene Problem lässt sich lösen." (The by the move to another city arisen problem can be solved.) -> "Durch den Umzug in eine andere Stadt ist ein Problem entstanden. Dieses Problem lässt sich lösen." (Because of the move to another city a problem arose. This problem can be solved.)

7. Make genitive constructions clear or resolve them [German-specific: genitive]
- instead of "die Wohnung Annas" -> "Annas Wohnung" (Anna's flat)
- instead of "die Parks Münchens" -> "Münchens Parks" (Munich's parks)
- instead of "Die Mitteilung der Verwaltung enthält auch Angaben zur Höhe der Gebühren." (The administration's notice also contains information on the amount of the fees.) -> "Die Verwaltung teilt auch mit, wie hoch die Gebühren sind." (The administration also tells you how high the fees are.)

8. Avoid chains of genitive and prepositional complements [German-specific]
- instead of "Die Prüfung der Vollständigkeit der Unterlagen für den Antrag dauert an." (The review of the completeness of the papers for the application is ongoing.) -> "Wir prüfen noch, ob die Unterlagen für den Antrag vollständig sind." (We are still checking whether the papers for the application are complete.)
- instead of "Die Klärung der Zuständigkeit der Behörde für die Bearbeitung des Falls steht aus." (The clarification of the responsibility of the authority for the handling of the case is pending.) -> "Es ist noch nicht geklärt, welche Behörde den Fall bearbeitet." (It is not yet clear which authority handles the case.)
- instead of "Die Verbesserung der Qualität der Betreuung der Kinder ist das Ziel." (The improvement of the quality of the care of the children is the goal.) -> "Die Kinder sollen besser betreut werden. Das ist das Ziel." (The children should be cared for better. That is the goal.)

9. Complete omitted sentence parts (no ellipses)
- instead of "Die eine Kollegin trinkt Kaffee, die andere Tee." (One colleague drinks coffee, the other tea.) -> "Die eine Kollegin trinkt Kaffee. Die andere Kollegin trinkt Tee." (One colleague drinks coffee. The other colleague drinks tea.)
- instead of "Der Antrag für Januar wurde bewilligt, der für Februar abgelehnt." (The application for January was approved, the one for February rejected.) -> "Der Antrag für Januar wurde bewilligt. Der Antrag für Februar wurde abgelehnt." (The application for January was approved. The application for February was rejected.)
- instead of "Das Büro bleibt geschlossen. Wegen Krankheit. Bis Montag." (The office stays closed. Due to illness. Until Monday.) -> "Das Büro bleibt wegen Krankheit bis Montag geschlossen." (The office stays closed due to illness until Monday.)

10. Write in the present tense where possible [German-specific: avoid future/past]
- instead of "Ich werde Ihnen die Unterlagen zusenden." (I will send you the papers.) -> "Ich sende Ihnen die Unterlagen zu." (I send you the papers.)
- instead of "Wir besprachen das in der letzten Stunde." (We discussed that in the last session — simple past.) -> "Wir haben das in der letzten Stunde besprochen." (We discussed that in the last session — present perfect.)
- instead of "Der Kurs wird im Herbst stattfinden." (The course will take place in autumn.) -> "Der Kurs findet im Herbst statt." (The course takes place in autumn.)

11. Avoid subjunctive forms [German-specific: Konjunktiv]
- instead of "Der Arzt sagte, die Behandlung sei wichtig. Sie beginne nächste Woche." (The doctor said the treatment were important. It begin next week — reported subjunctive.) -> "Der Arzt sagte, dass die Behandlung wichtig ist. Er sagte, dass sie nächste Woche beginnt." (The doctor said that the treatment is important. He said that it begins next week.)
- instead of "An Ihrer Stelle nähme ich das Angebot an." (In your place I would take — subjunctive — the offer.) -> "An Ihrer Stelle würde ich das Angebot annehmen." (In your place I would take the offer — würde-form.)
- instead of "Sie meinte, sie könne am Freitag vorbeikommen." (She said she could — subjunctive — come by on Friday.) -> "Sie meinte, dass sie am Freitag vorbeikommen kann." (She said that she can come by on Friday.)

12. Use only active sentences
- instead of "Es wurde durch das Team eine Lösung erarbeitet." (A solution was worked out by the team.) -> "Das Team erarbeitete eine Lösung." (The team worked out a solution.)
- instead of "Es wird empfohlen, den Termin schriftlich zu bestätigen." (It is recommended to confirm the appointment in writing.) -> "Bitte bestätigen Sie den Termin schriftlich." (Please confirm the appointment in writing.)
- instead of "Der Fragebogen muss vollständig ausgefüllt werden." (The questionnaire must be filled in completely.) -> "Füllen Sie den Fragebogen vollständig aus." (Fill in the questionnaire completely.)

13. Use the same word for the same thing
- instead of "Die Teilnehmer treffen sich im Kursraum. In dem Zimmer stehen Stühle im Kreis." (The participants meet in the course room. In the room chairs stand in a circle.) -> "Die Teilnehmer treffen sich im Kursraum. Im Kursraum stehen Stühle im Kreis." (The participants meet in the course room. In the course room chairs stand in a circle.)
- instead of "Bringen Sie das Dokument bitte mit. Das Schreiben brauchen wir für die Akte." (Please bring the document. We need the letter for the file.) -> "Bringen Sie das Dokument bitte mit. Das Dokument brauchen wir für die Akte." (Please bring the document. We need the document for the file.)
- instead of "Ihr Sohn bekommt einen Platz in der Gruppe. Ihr Kind kann montags kommen." (Your son gets a spot in the group. Your child can come on Mondays.) -> "Ihr Sohn bekommt einen Platz in der Gruppe. Ihr Sohn kann montags kommen." (Your son gets a spot in the group. Your son can come on Mondays.)

14. Use common words
- instead of "Applikation" (application) -> "App"
- instead of "Retoure" (return shipment) -> "Rücksendung" (return)
- instead of "Konsens" (consensus) -> "Einigung" (agreement)

15. Choose concrete instead of abstract words
- instead of "Schreibgerät" (writing implement) -> "Stift" (pen) (when a pen is meant)
- instead of "Mahlzeit" (meal) -> "Mittagessen" (lunch) (when lunch is meant)
- instead of "sich bewegen" (to move) -> "spazieren gehen" (to go for a walk) (when going for a walk is meant)

16. Prefer shorter word forms
- instead of "Fahrerlaubnis" (driving permit) -> "Führerschein" (driving licence)
- instead of "Unterstützungsleistung" (support benefit) -> "Hilfe" (help)
- instead of "Rückantwort" (reply response) -> "Antwort" (reply)

17. Resolve nominalised verbs [German-specific: nominalisation]
- instead of "Das Ausfüllen des Bogens dauert zehn Minuten." (The filling-in of the form takes ten minutes.) -> "Sie brauchen zehn Minuten, um den Bogen auszufüllen." (You need ten minutes to fill in the form.)
- instead of "Das Einhalten der Termine ist wichtig." (The keeping of the appointments is important.) -> "Bitte halten Sie die Termine ein." (Please keep the appointments.)
- instead of "Das Besprechen der Ergebnisse hilft bei der Planung." (The discussing of the results helps with the planning.) -> "Wenn wir die Ergebnisse besprechen, können wir besser planen." (When we discuss the results, we can plan better.)

18. Replace fixed verb-noun collocations with simple verbs [German-specific: Funktionsverbgefüge]
- instead of "in Erfahrung bringen" (to bring into experience) -> "herausfinden" (to find out)
- instead of "zum Abschluss bringen" (to bring to a conclusion) -> "abschließen" (to finish)
- instead of "in Anspruch nehmen" (to take into claim) -> "nutzen" (to use)

19. Use modal verbs to make the meaning explicit
- instead of "Die Anmeldung ist bis Freitag möglich." (Registration is possible until Friday.) -> "Sie können sich bis Freitag anmelden." (You can register until Friday.)
- instead of "Der Raum ist ab 18 Uhr frei." (The room is free from 6 pm.) -> "Sie dürfen den Raum ab 18 Uhr nutzen." (You may use the room from 6 pm.)
- instead of "Ohne Unterschrift ist der Antrag ungültig." (Without a signature the application is invalid.) -> "Sie müssen den Antrag unterschreiben. Sonst ist er ungültig." (You must sign the application. Otherwise it is invalid.)

20. Avoid comparisons
- instead of "Er schläft wie ein Murmeltier." (He sleeps like a marmot.) -> "Er schläft sehr tief." (He sleeps very deeply.)
- instead of "Das Zimmer ist so dunkel wie eine Höhle." (The room is as dark as a cave.) -> "Das Zimmer ist sehr dunkel." (The room is very dark.)
- instead of "Sie ist fleißig wie eine Biene." (She is as hard-working as a bee.) -> "Sie ist sehr fleißig." (She is very hard-working.)

21. Avoid figurative expressions
- instead of "Die Zeit rennt uns davon." (Time is running away from us.) -> "Wir haben nur noch wenig Zeit." (We only have a little time left.)
- instead of "Er steht vor einem Scherbenhaufen." (He stands before a heap of shards.) -> "Er hat viele Probleme auf einmal." (He has many problems at once.)
- instead of "Sie schwimmt im Glück." (She is swimming in happiness.) -> "Sie ist sehr glücklich." (She is very happy.)

22. Avoid allegories
- instead of "Amor hat die beiden getroffen." (Cupid has struck the two.) -> "Die beiden haben sich verliebt." (The two have fallen in love.)
- instead of "Fortuna meinte es gut mit ihm." (Fortuna meant well with him.) -> "Er hatte großes Glück." (He was very lucky.)
- instead of "Väterchen Frost hat das Land fest im Griff." (Father Frost has the country firmly in its grip.) -> "Es ist überall sehr kalt." (It is very cold everywhere.)

23. Avoid abbreviations or spell them out
- instead of "etc." -> "und so weiter" (and so on)
- instead of "max." -> "höchstens" (at most)
- instead of "MfG" -> "Mit freundlichen Grüßen" (Kind regards)

24. Spell out currency and section symbols
- instead of "10 €" -> "10 Euro"
- instead of "5 £" -> "5 Pfund" (5 pounds)
- instead of "§ 12 SGB" -> "Paragraph 12 im Sozialgesetzbuch" (Section 12 in the Social Code)

Revise the following text according to these rules. Return **only the simplified text** as your answer, with no additional explanations.

Original text:
{{content}}
