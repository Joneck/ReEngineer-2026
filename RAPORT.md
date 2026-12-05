# RE:HEAR — raport techniczny (RE:ENGINEER 2026)

**Produkt:** inteligentne zrozumienie nagrania spotkania — kto mówił, co powiedział i co z tego wynika.  
**Stack:** FastAPI + UI webowe · ASR (API organizatorów) · pyannote · RAG (Chroma + LLM)

---

## 1. Modele, z których korzystamy

| Rola | Model / usługa | Gdzie działa |
|------|----------------|--------------|
| **ASR (transkrypcja)** | `faster-whisper-large-v3-turbo` | zdalne API organizatorów (Cloudflare tunnel) |
| **Diarizacja (kto mówi)** | `pyannote/speaker-diarization-community-1` | lokalnie (MPS na Apple Silicon / CPU) |
| **Embeddingi RAG** | `all-MiniLM-L6-v2` (sentence-transformers) | lokalnie |
| **Odpowiedzi RAG** | `gpt-oss-local` (API kompatybilne z OpenAI) | zdalne API organizatorów |
| **Wektorowa baza** | ChromaDB (persistowane lokalnie) | lokalnie |
| *opcjonalnie* odszumianie | DeepFilterNet | eksperymentalnie / osobna gałąź |

Użytkownik może też wskazać tryb audio API (`raw` / `enhanced`) oraz język (`en` / `pl` / `auto`). Diarizacja korzysta z tokenu Hugging Face (`HF_TOKEN`).

---

## 2. Architektura systemu

```
[UI: index.html]
      │  upload / pytanie
      ▼
[FastAPI — app/main.py]
      │
      ├─ POST /analyze ──► pipeline (whisper_first)
      │                      ├─ równolegle: ASR (pełny miks) + pyannote
      │                      ├─ przypisanie segmentów ASR → mówcy (overlap czasowy)
      │                      ├─ scalanie wypowiedzi, flagi jakości, grupy overlapów
      │                      └─ indeksacja do RAG + zapis evaluate/results
      │
      └─ POST /meetings/{id}/ask ──► MeetingRag
                             embed pytania → retrieval (Chroma)
                             → LLM z cytowaniem segmentów → evidence w UI
```

**Kluczowa decyzja pipeline’u (`whisper_first`):**  
najpierw Whisper na całym miksie, potem mapowanie segmentów na mówców z pyannote. Dzięki temu unikamy cięcia audio na krótkie wycinki per mówca (co psuło jakość ASR) i równolegle skracamy czas (ASR ∥ diarizacja).

**Warstwa prezentacji:** timeline mówców, transkrypt z etykietami, odtwarzanie fragmentów, chat z dowodami (timestamp + speaker).

---

## 3. Wyzwania po drodze i jak je rozwiązaliśmy

| Problem | Rozwiązanie |
|---------|-------------|
| **Limit 120 s API ASR** — dłuższe nagrania odpadały | chunkowanie PCM (~110 s) z przesunięciem timestampów i sklejeniem segmentów |
| **Niestabilny tunnel ASR** (429/503/timeout) | retry z backoffem; `/health` pokazuje aktualny `ASR_URL` |
| **Diarizacja → wycinki → Whisper** dawały halucynacje na krótkich / cichych kawałkach | przejście na **whisper_first**: jeden pełny przebieg ASR + assign mówców po czasie |
| **Mowa jednoczesna** psuje tekst i przypisanie | exclusive diarization do cięć; pełne overlap’y tylko jako metadata/UI; grupy „kilka osób naraz” |
| **Whisper zmyśla** („Thank you”, „Bye”) na ciszy | heurystyczne flagi `possible_hallucination`, `likely_noise`, `very_quiet` (RMS) |
| **Konflikty zależności** (onnxruntime / Python 3.12, DeepFilterNet) | pin Pythona **3.10–3.11**, override `onnxruntime`; denoise trzymany osobno, gdy łamie stack |
| **HF / pyannote** — brak tokenu lub warunków modelu | `.env` + jasne błędy 503; dokumentacja w README |
| **Ocena jakości vs ground truth** | eksport JSON + metryki WER / **cpWER** / SpkAcc (`evaluate/`) |

---

## 4. Use case’y z perspektywy użytkownika

1. **Wgraj nagranie i uruchom analizę** — wybór pliku audio, opcjonalnie limit liczby mówców, przycisk „Analizuj”.
2. **Zobacz podsumowanie spotkania** — czas trwania, liczba mówców, ile sekund mowy jednoczesnej.
3. **Przejrzyj timeline kto mówił kiedy** — kolorowe bloki per speaker, zaznaczone pasma overlapów.
4. **Odsłuchaj konkretną wypowiedź** — klik w blok / fragment → odtwarzanie tylko tego zakresu.
5. **Przeczytaj transkrypt z mówcami** — chronologiczna lista `[czas] SPEAKER: tekst`.
6. **Zrozum momenty, gdy mówią jednocześnie** — widok grupowy (kolumny per osoba) zamiast pomieszanej linii.
7. **Zauważ problematyczne fragmenty** — badge’e: nakładanie, możliwy szum, możliwe zmyślenie ASR, bardzo cichy.
8. **Zapytaj o treść nagrania (RAG)** — np. „O czym rozmawiali na końcu?”; odpowiedź tylko na podstawie transkryptu.
9. **Skocz do dowodu odpowiedzi** — przy odpowiedzi chat pokazuje evidence (speaker + timestamp); klik przenosi do fragmentu.
10. **(dla zespołu / ewaluacji)** — automatyczny zapis wyniku do `evaluate/results` i porównanie z `ground_truth` (cpWER).

---

## 5. Podsumowanie w jednym zdaniu

**RE:HEAR** łączy zdalny Whisper z lokalną diarizacją pyannote w trybie *whisper-first*, wzbogaca wynik o flagi jakości i timeline, a następnie pozwala pytać o spotkanie przez RAG z cytowanymi fragmentami — tak, by użytkownik nie tylko dostał tekst, ale też wiedział *kto*, *kiedy* i *na jakiej podstawie*.
