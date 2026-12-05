from pathlib import Path
import torchaudio
from tempfile import NamedTemporaryFile
from df.enhance import enhance, init_df, load_audio, save_audio

class Denoise:
    def __init__(self, temp_dir: str = "temp"):
        # 1. Inicjalizacja domyślnego modelu i stanu przetwarzania
        self.model, self.df_state, _ = init_df()
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def deepFilterDenoise(self, audio_path):
        input_path = Path(audio_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {input_path}")

        with NamedTemporaryFile(dir=self.temp_dir, suffix=".wav", delete=False) as tmp_file:
            output_path = Path(tmp_file)
            # 2. Wczytanie audio z dopasowaniem sample rate do modelu
        noisy_audio, _ = load_audio(str(input_path), sr=self.df_state.sr())

        # 3. Odszumienie sygnału (zwraca tensor audio)
        enhanced_audio = enhance(self.model, self.df_state, noisy_audio)

        # 4. Zapis wyniku do pliku
        save_audio(str(output_path), enhanced_audio, self.df_state.sr())

        return output_path