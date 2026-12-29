# AI_NOTES

Codex assisted with implementation, review and offline tests. Changes were checked against source text and Pydantic validation. Groq was not called during this final work. Four targeted Ollama refreshes for p08/p14/p48/p13 and three relation pilots for p20/p25/p31 used captured usage of 24,246 tokens total. The three unsuccessful relation pilots and their raw answers remain under `responses/pilots/`, outside the normal replay cache.

Observed agent error: the cache compatibility path calculated an old response key with the strict schema instead of the historical schema. A clean replay exposed 15 cache misses. The lookup was corrected and the replay then completed offline; old raw responses were retained.

Observed model errors: on p20 a pilot put Dina's name in the participant field for a role, so subject validation rejected it. On p25 it omitted Timur and returned only Ruslan; on p31 it returned Timur's roles without the annotated relation. The same three pilots added no accepted relation and reduced mention recall, so they were not included in the main replay. In the scored cache, p15's birth and qualification details appeared as two generic biography claims rather than the five typed gold facts. No missing facts or relations were entered manually.
