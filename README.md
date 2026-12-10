# ASR Bench

Local Automatic Speech Recognition (ASR) benchmarking suite in Python for evaluating speech-to-text models, microphone input, and vocabulary accuracy.

## Structure
- `asr_bench.py` — Main benchmark runner
- `frases.txt` / `vocab.txt` — Test phrases and target vocabulary
- `1_Verificar_Microfone.bat`, `2_Gravar_Frases.bat`, `3_Executar_Benchmark.bat` — Helper scripts for Windows

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python asr_bench.py
```
