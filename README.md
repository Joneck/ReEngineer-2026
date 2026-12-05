# RE:HEAR

RE:HEAR analizuje nagrania spotkań: tworzy transkrypcję z czasami, przypisuje wypowiedzi do mówców, pokazuje wynik na osi czasu i pozwala zadawać pytania o treść nagrania. Wynik analizy można przejrzeć w przeglądarce, pobrać w formacie TXT, CSV lub JSON oraz wykorzystać do ewaluacji.

<<<<<<< HEAD
## Rekomendowany sposób użycia

> **REKOMENDUJEMY SKORZYSTANIE Z HOSTOWANEJ WERSJI: [https://mac.rehear.dpdns.org/](https://mac.rehear.dpdns.org/)**
>
> Lokalna instalacja pobiera duże biblioteki do preprocessingu, diarizacji i wyszukiwania semantycznego, co może długo trwać i wymaga przygotowania środowiska. Do lokalnej analizy potrzebny jest również plik `.env` z tokenem Hugging Face oraz lokalnie zainstalowany FFmpeg. Wersja hostowana pozwala ominąć tę konfigurację.

## Jak działa projekt

```mermaid
flowchart TD
    %% ===== A. WGRANIE I PRZETWARZANIE =====
    A0([A. Użytkownik wgrywa plik WAV])
    A1["A1. Przyjęcie pliku<br/>Usługa: FastAPI, POST /recordings<br/>Cel: walidacja WAV, start przetwarzania w tle (BackgroundTasks), status w GET /recordings/:id/status"]
    A2["A2. Normalizacja i jakość<br/>Usługa: ffmpeg + numpy (lokalnie)<br/>Cel: WAV PCM16 mono 16 kHz, SNR, clipping, procent ciszy"]
    A3["A3. Odszumianie<br/>Usługa: DeepFilterNet (lokalnie)<br/>Cel: poprawa sygnału, tylko gdy niski SNR i gdy test WER pokazuje zysk, wynik z powrotem do 16 kHz o tej samej długości"]
    A4["A4. Podział na mówców<br/>Usługa: pyannote.audio (lokalnie)<br/>Cel: tury SPK_0, SPK_1... z czasem start-end i flagą overlap"]
    A5["A5. Cięcie na fragmenty<br/>Usługa: ffmpeg (lokalnie)<br/>Cel: jeden plik na turę, sklejenie tur tego samego mówcy z przerwą poniżej 1 s, margines 0.2 s"]
    A6["A6. Transkrypcja fragmentów, po kolei<br/>Usługa: Faster-Whisper Large V3 Turbo, POST $ASR_URL/asr/transcribe<br/>Cel: tekst fragmentu, czas = start fragmentu + czas z ASR<br/>Parametry: audio_mode=raw, language=en, retry przy 429/503"]
    R[("A7. Zapis wyniku: result.json<br/>Usługa: plik JSON<br/>Cel: segmenty (speaker, start, end, text, flagi), jakość nagrania, czasy etapów")]

    A0 --> A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> R
    A2 -.->|"pominięcie, gdy SNR wysoki"| A4

    %% ===== B. ODSŁUCH W TRAKCIE PRZETWARZANIA =====
    B0([B. Użytkownik chce posłuchać nagrania w trakcie przetwarzania])
    B1["B1. Odtwarzacz oryginału<br/>Usługa: FastAPI, GET /recordings/:id/audio + frontend HTML (tag audio)<br/>Cel: słuchanie od razu po uploadzie, obok pasek postępu etapów"]
    B2["B2. Podmiana na wersję odszumioną<br/>Usługa: FastAPI, GET /recordings/:id/audio (parametr wersji)<br/>Cel: po zakończeniu odszumiania można przełączyć wersję, długość nagrania bez zmian"]
    B3([Użytkownik słucha pliku, gdy przetwarzanie trwa])

    B0 --> B1 --> B3
    A1 -.->|"plik dostępny"| B1
    A3 -.->|"wersja gotowa"| B2
    B1 -.-> B2
    B2 -.-> B3

    %% ===== C. PRZEGLĄD TRANSKRYPTU =====
    C0([C. Użytkownik otwiera transkrypt])
    C1["C1. Widok transkryptu<br/>Usługa: FastAPI, GET /recordings/:id/transcript + frontend HTML<br/>Cel: lista wypowiedzi: mówca, czas, tekst, flagi niepewności, jakość nagrania i czasy przetwarzania"]
    C2["C2. Odsłuch wypowiedzi<br/>Usługa: FastAPI, GET /recordings/:id/clip (parametry start, end) + ffmpeg (lokalnie)<br/>Cel: klik w wypowiedź odtwarza przedział start-end"]
    C3([Użytkownik widzi transkrypt z mówcami i odsłuchuje dowolny fragment])

    C0 --> C1 --> C2 --> C3
    R -->|"dane"| C1

    %% ===== D. PYTANIA O TREŚĆ =====
    D0([D. Użytkownik zadaje pytanie])
    D1["D1. Przyjęcie pytania<br/>Usługa: FastAPI, POST /recordings/:id/ask<br/>Cel: odbiór tekstu pytania"]
    D2{"D2. Rodzaj pytania<br/>Usługa: logika własna (Python)<br/>Cel: cytat Who says czy pytanie otwarte"}
    D3["D3. Wyszukiwanie cytatu<br/>Usługa: rapidfuzz (lokalnie)<br/>Cel: dopasowanie cytatu do segmentów, wynik: mówca i przedział"]
    D4{"D4. Dopasowanie wystarczające?<br/>Usługa: logika własna (Python)<br/>Cel: próg podobieństwa"}
    D4b["D4b. Wybór fragmentów (RAG)<br/>Usługa: rank-bm25 (lokalnie)<br/>Cel: top-k segmentów pasujących do pytania + sąsiednie segmenty jako kontekst, gdy transkrypt mieści się w kontekście LLM przekazuje całość"]
    D5["D5. Odpowiedź modelu<br/>Usługa: LLM gpt-oss-local (zapas: bielik-7b), POST $LLM_URL/v1/chat/completions<br/>Cel: odpowiedź wyłącznie z przekazanych segmentów z id lub informacja o braku danych<br/>Parametry: stream=false, max_tokens 1024+, json_object"]
    D6{"D6. Weryfikacja odpowiedzi<br/>Usługa: walidator własny (Python)<br/>Cel: czy cytowane id segmentów istnieją i pasują do treści"}
    D7["D7. Złożenie odpowiedzi<br/>Usługa: FastAPI + ffmpeg (lokalnie)<br/>Cel: odpowiedź, mówca, przedział czasu, flagi niepewności, link do fragmentu audio"]
    D8([Użytkownik widzi odpowiedź, mówcę, przedział i odtwarzacz źródła])
    DN([Użytkownik widzi: brak wystarczających danych])

    D0 --> D1 --> D2
    D2 -->|"cytat Who says"| D3
    D2 -->|"pytanie otwarte"| D4b
    D3 --> D4
    D4 -->|"tak"| D7
    D4 -->|"nie, np. parafraza"| D4b
    D4b -->|"wybrane segmenty"| D5
    D5 --> D6
    D6 -->|"ok"| D7
    D6 -->|"błąd"| DN
    D7 --> D8
    R -->|"segmenty"| D3
    R -->|"segmenty"| D4b

    %% ===== E. RAPORTY =====
    E0([E. Użytkownik prosi o raport])
    E1["E1. Raport statystyczny<br/>Usługa: FastAPI, POST /recordings/:id/report + Python (pandas) na result.json<br/>Cel: czas mówienia per mówca, cisze, nakładanie się mówców, liczba wypowiedzi, tempo mówienia"]
    E2["E2. Raport opisowy<br/>Usługa: LLM gpt-oss-local, POST $LLM_URL/v1/chat/completions<br/>Cel: streszczenie, decyzje i zadania z cytowaniem id segmentów"]
    E3["E3. Weryfikacja raportu<br/>Usługa: walidator własny (Python)<br/>Cel: sprawdzenie id, usunięcie zdań bez źródła"]
    E4["E4. Złożenie raportu<br/>Usługa: FastAPI + ffmpeg (lokalnie)<br/>Cel: tekst i tabele z odnośnikami do przedziałów audio"]
    E5([Użytkownik widzi raport z możliwością odsłuchu źródeł])

    E0 --> E1
    E1 --> E4
    E1 -.->|"opcjonalnie"| E2
    E2 -.-> E3
    E3 -.-> E4
    E4 --> E5
    R -->|"dane"| E1
    R -.->|"segmenty"| E2

    %% ===== KOLORY =====
    classDef ext fill:#fff3cd,stroke:#b8860b,color:#000
    classDef local fill:#e7f1ff,stroke:#3b6fb6,color:#000
    classDef opt fill:#f3e5f5,stroke:#8e24aa,stroke-dasharray:5 5,color:#000
    classDef out fill:#e6f4ea,stroke:#2e7d32,color:#000
    classDef start fill:#ffffff,stroke:#555,color:#000

    class A6,D5 ext
    class A1,A2,A4,A5,R,C1,C2,B1,D1,D2,D3,D4,D4b,D6,D7,E1,E4 local
    class A3,B2,E2,E3 opt
    class A0,B0,C0,D0,E0 start
    class B3,C3,D8,DN,E5 out
```

### Przebieg analizy

1. Interfejs wysyła nagranie do `POST /analyze`. Obecnie żądanie jest synchroniczne: przeglądarka czeka na zakończenie analizy. Nie obsługujemy analizy wielu nagrań jednocześnie przez ich koszt obliczeniowy
2. FFmpeg dekoduje plik do mono PCM16 16 kHz. Ten oryginalny sygnał jest wejściem analizy.
3. Równolegle wykonywane są: transkrypcja przez zewnętrzne API Faster-Whisper Large V3 Turbo oraz diarizacja przez lokalny model `pyannote/speaker-diarization-community-1`.
4. Każdy segment transkrypcji jest przypisywany do tury mówcy, z którą pokrywa się czasowo najmocniej. Gdy nie ma pokrycia, używana jest najbliższa tura. Sąsiednie segmenty tego samego mówcy mogą być łączone.
5. Pipeline oblicza metadane i ostrzeżenia, m.in. nakładanie się wypowiedzi, cichy fragment, brak rozpoznanego tekstu i słabe dopasowanie ASR do diarizacji. Wskaźnik niepewności jest heurystyką, a nie prawdopodobieństwem podanym przez model.
6. Tekst i metadane wypowiedzi są indeksowane lokalnie przez Sentence Transformers i ChromaDB. Pytanie użytkownika pobiera do sześciu pasujących segmentów i przekazuje je do skonfigurowanego zewnętrznego API modelu językowego. Odpowiedź zawiera odnośniki do segmentów, gdy model je zwróci.
7. Interfejs prezentuje transkrypt, mówców, znaczniki czasu, nakładanie, ostrzeżenia i czasy etapów. Kliknięcie wypowiedzi odtwarza odpowiadający jej przedział nagrania.

Odszumiona wersja jest generowana dopiero na żądanie podczas odsłuchu. Domyślny filtr `spectral_gate` służy wyłącznie do podglądu; transkrypcja i diarizacja są wykonywane na oryginalnym nagraniu.

## Funkcje dostępne w aplikacji

- `POST /analyze` — transkrypcja, diarizacja, ostrzeżenia, indeks RAG i zapis JSON do ewaluacji.
- `POST /transcribe` — sam wynik ASR, bez diarizacji w odpowiedzi.
- `POST /meetings/{meeting_id}/ask` — pytanie o treść konkretnego nagrania.
- `GET` i `PUT /meetings/{meeting_id}/speakers` — odczyt i zmiana etykiet mówców. Etykieta nie zmienia identyfikatora ani wyniku analizy.
- `GET /meetings/{meeting_id}/audio` — oryginalny dźwięk użyty do analizy.
- `GET /meetings/{meeting_id}/audio/denoised` — odszumiony podgląd do odsłuchu.
- `GET /health` — stan usługi, używane modele, adres ASR oraz informacja, czy ustawiono `HF_TOKEN`.
- Interfejs umożliwia pobranie transkryptu w TXT, CSV i JSON.

Interaktywna dokumentacja API jest dostępna pod adresem `/docs` po uruchomieniu serwera.

## Ograniczenia i przyjęte założenia

- **Język:** Oprogramowanie było testowane na języku angielskim
- **Tryb audio w UI:** interfejs korzysta z domyślnego `audio_mode=raw`. API przyjmuje również tryb `enhanced`, ale interfejs nie udostępnia obecnie przełącznika.
- **Limit pliku:** backend przyjmuje pliki do 50 MiB. Obsługiwany format zależy od dekoderów FFmpeg. ASR dzieli długie nagrania na fragmenty do 110 sekund; długość nagrania wpływa na czas i zasoby potrzebne do diarizacji.
- **Zależności zewnętrzne:** tekst jest wysyłany do usługi ASR organizatora, a pytanie wraz z pobranymi fragmentami transkryptu do skonfigurowanego API LLM. Dostępność tych usług jest wymagana dla odpowiednich funkcji.
- **Mówcy:** model diarizacji nadaje techniczne etykiety, np. `SPEAKER_00`; można je personalizować
- **Dokładność:** czasy i tekst są szacunkami modeli. Przypisanie mówcy opiera się na czasie segmentu, więc błędy transkrypcji lub diarizacji mogą wpływać na siebie. Ostrzeżenia i niepewność są heurystyczne; warto odsłuchać oznaczone fragmenty.
- **Odszumianie:** obecnie jest to opcjonalny podgląd do odsłuchu, a nie etap poprawiający wejście ASR. Nie należy interpretować go jako gwarantowanej poprawy rozpoznawania.
- **Przechowywanie:** pliki JSON z ewaluacją są zapisywane lokalnie w `evaluate/results/`. Baza ChromaDB jest domyślnie przechowywana w `rag_hf_db/`. Oryginalny i odszumiony dźwięk oraz identyfikatory aktywnych spotkań są trzymane w pamięci procesu; po restarcie serwera trzeba ponownie przesłać nagranie, aby kontynuować rozmowę z nim.
- **Przetwarzanie:** analiza nie działa jako zadanie w tle i nie udostępnia endpointu statusu postępu. Długie nagrania mogą długo blokować żądanie.

## Uruchomienie lokalne w Windows

Lokalne uruchomienie wymaga Python 3.10–3.12, FFmpeg dostępnego w `PATH`, tokena Hugging Face oraz zgody na warunki modelu [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1). Instalacja bibliotek ML może zająć sporo czasu i miejsca na dysku.

Po sklonowaniu repozytorium:

```powershell
cd ReEngineer-2026
py -3.12 -m pip install --upgrade pip uv
uv sync
Copy-Item .env.example .env
notepad .env
```

W `.env` wpisz swój token:

```dotenv
HF_TOKEN=hf_twoj_token
```

Domyślne adresy ASR i RAG są ustawione w kodzie; można je nadpisać zmiennymi `ASR_URL`, `RAG_API_BASE_URL`, `RAG_API_KEY` i `RAG_CHAT_MODEL` w `.env`. Następnie sprawdź FFmpeg i uruchom aplikację:

```powershell
ffmpeg -version
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

Interfejs: [http://127.0.0.1:8001/](http://127.0.0.1:8001/)

Healthcheck: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)

Dokumentacja API: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

Jeśli PowerShell blokuje `uv sync`, uruchom w nowym oknie PowerShell po instalacji `uv`; politykę można tymczasowo ominąć dla pojedynczej komendy przez `powershell -ExecutionPolicy Bypass -Command "uv sync"`.

## Ewaluacja jakości

Wyniki `/analyze` zapisywane są jako `evaluate/results/<id>.json`. Ewaluator offline porównuje je z `evaluate/ground_truth.json` i podaje:

- **WER** — błąd rozpoznania słów bez uwzględnienia mówcy;
- **cpWER** — główna metryka, uwzględniająca tekst i optymalne dopasowanie etykiet mówców (niżej = lepiej);
- **SpkAcc** — część czasu mowy przypisana do właściwego mówcy po dopasowaniu etykiet (wyżej = lepiej).

Z katalogu `evaluate` uruchom:

```powershell
cd evaluate
python evaluate.py results/ ground_truth.json --label "nazwa przebiegu"
```

Historia przebiegów jest dopisywana do `evaluate/eval_history.jsonl`. Do sprawdzenia ewaluatora przed uzyskaniem własnych wyników można utworzyć mock:

```powershell
python make_mock_results.py ground_truth.json --level medium --out results_mock
python evaluate.py results_mock/ ground_truth.json --label "mock medium"
```

## Struktura projektu

```text
ReEngineer-2026/
├── app/
│   ├── static/
│   │   └── index.html          # Interfejs użytkownika
│   ├── main.py                 # Aplikacja FastAPI i endpointy HTTP
│   ├── pipeline.py             # Przetwarzanie audio i łączenie ASR z diarizacją
│   ├── asr.py                   # Klient zewnętrznego API transkrypcji
│   ├── diarization.py           # Diarizacja pyannote.audio
│   ├── audio.py                 # Dekodowanie, konwersja i metryki audio
│   └── export_eval.py           # Zapis wyniku analizy do JSON dla ewaluatora
├── evaluate/
│   ├── evaluate.py              # Ewaluacja WER, cpWER i SpkAcc oraz historia
│   ├── make_mock_results.py     # Generator przykładowych wyników
│   ├── ground_truth.json        # Dane referencyjne
│   ├── results/                 # Wyniki z aplikacji
│   ├── results_good/            # Przykładowe wyniki mock: dobry poziom
│   ├── results_medium/          # Przykładowe wyniki mock: średni poziom
│   ├── results_bad/             # Przykładowe wyniki mock: słaby poziom
│   └── eval_history.jsonl       # Historia porównań ewaluatora
├── scripts/
│   ├── run_eval.py              # Uruchomienie analizy i ewaluacji klipów
│   └── test_clips.py            # Wysyłanie klipów do lokalnego endpointu ASR
├── rag.py                       # Indeksowanie transkryptu i odpowiadanie na pytania
├── denoise.py                   # Generowanie odszumionego podglądu audio
├── pyproject.toml               # Zależności i konfiguracja projektu
├── uv.lock                      # Zablokowane wersje zależności
├── .env.example                 # Przykładowa konfiguracja zmiennych środowiskowych
└── README.md                    # Opis projektu i instrukcje
```

## Konfiguracja

Zmienne środowiskowe opisane w `.env.example`:

| Zmienna | Znaczenie |
| --- | --- |
| `HF_TOKEN` | Token Hugging Face wymagany przez lokalny model diarizacji. |
| `ASR_URL` | Adres endpointu transkrypcji ASR. |
| `RAG_API_BASE_URL` | Bazowy adres API zgodnego z OpenAI dla odpowiedzi RAG. |
| `RAG_API_KEY` | Klucz do API RAG. |
| `RAG_CHAT_MODEL` | Nazwa modelu czatu RAG. |
| `DIARIZATION_DEVICE` | Urządzenie diarizacji, np. `cpu` lub `mps`. |

Plik `.env` jest lokalny i nie należy go commitować.
=======
## Instrukcje wg systemu

| System | Plik |
|--------|------|
| **macOS** | [README-macOS.md](README-macOS.md) |
| **Windows** | [README-Windows.md](README-Windows.md) |
| **Linux** | [README-Linux.md](README-Linux.md) |
| **Docker** | poniżej |

W skrócie: zainstaluj **uv** + **ffmpeg**, ustaw `HF_TOKEN` w `.env`, odpal skrypt `dev`.

- macOS / Linux → `./scripts/dev.sh`
- Windows (PowerShell) → `.\scripts\dev.ps1`

UI po starcie: **http://127.0.0.1:8001/**

### Docker (wszędzie z Dockerem)

Wymaga pliku `.env` z `HF_TOKEN=hf_...` (skopiuj z `.env.example`). Obraz jest CPU-only.

```bash
cp .env.example .env   # wstaw prawdziwy HF_TOKEN
docker compose up --build
```

UI: **http://127.0.0.1:8001/** · Health: `curl http://127.0.0.1:8001/health`

Cache modeli HF i indeks RAG są w named volumes (`rehear-hf-cache`, `rehear-rag`) — przetrwają restart. Pierwszy build ściąga torch (~1 GB); pierwszy `/analyze` pobiera wagi pyannote.

## Wspólne wymagania

- Python **3.10** (pin w `.python-version`; OK 3.11 / 3.12)
- Hugging Face: token + akceptacja  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
- Pierwszy `uv sync` ściąga torch (~0.5–1 GB) — to normalne

## API

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR; zwraca m.in. `meeting_id` |
| `POST /meetings/{meeting_id}/ask` | pytanie RAG (`{"question":"..."}`) |
| `GET /health` | status / ASR URL / czy jest `HF_TOKEN` |

## Dev notes

- `.env` jest w `.gitignore` — każdy zakłada lokalnie (`cp` / `Copy-Item` z `.env.example`).
- Opcjonalne zmienne: `ASR_URL`, `RAG_API_BASE_URL`, `RAG_API_KEY`, `RAG_CHAT_MODEL`, `DIARIZATION_DEVICE` (`mps` / `cpu`).
- Eval / metryki: katalog `evaluate/` (osobny README).
>>>>>>> 4a9fd32d2ed77b13b2834df3263535977bc36515
