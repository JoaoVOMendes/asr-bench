#!/usr/bin/env python3
"""
ASR Benchmark Suite para Português (pt-BR)
Testa e compara Sherpa-ONNX (Parakeet TDT 0.6B v3 int8), Faster-Whisper (small, large-v3-turbo, etc.)
Mede Word Error Rate (WER), Latência (ms), e Real-Time Factor (RTF).
"""

import sys
import os
import time
import json
import re
import unicodedata
import argparse
from datetime import datetime
from pathlib import Path

# Garante suporte UTF-8 no terminal Windows sem erro de charmap/emojis
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent

# Normalização de texto para cálculo de WER
def normalize_text(text: str, remove_accents: bool = False) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    # Remove pontuações comuns
    text = re.sub(r'[.,\/#!$%\^&\*;:{}=\-_`~()?"\']', ' ', text)
    if remove_accents:
        # Remove acentos mantendo letras base
        nfkd = unicodedata.normalize('NFKD', text)
        text = "".join([c for c in nfkd if not unicodedata.combining(c)])
    # Normaliza espaços múltiplos
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_wer(reference: str, hypothesis: str, remove_accents: bool = False):
    import jiwer
    ref_clean = normalize_text(reference, remove_accents=remove_accents)
    hyp_clean = normalize_text(hypothesis, remove_accents=remove_accents)
    if not ref_clean and not hyp_clean:
        return 0.0
    if not ref_clean:
        return 1.0
    return jiwer.wer(ref_clean, hyp_clean)

# --- Gerenciador de Dispositivos de Áudio ---
def cmd_devices(args):
    import sounddevice as sd
    print("\n=== Dispositivos de Áudio de Entrada (Microfone) ===")
    devices = sd.query_devices()
    default_input = sd.default.device[0]
    
    input_found = False
    for idx, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            input_found = True
            is_default = " [* PADRÃO]" if idx == default_input else ""
            print(f"[{idx:2d}] {d['name']} (Canais: {d['max_input_channels']}, Taxa: {int(d['default_samplerate'])} Hz){is_default}")
    
    if not input_found:
        print("Nenhum microfone de entrada encontrado pelo sounddevice!")
    print("\nPara usar um dispositivo específico: python asr_bench.py record --device NUMERO")

# --- Gravador Interativo ---
def cmd_record(args):
    import sounddevice as sd
    import soundfile as sf
    import numpy as np

    frases_file = Path(args.frases)
    if not frases_file.is_absolute():
        frases_file = BASE_DIR / frases_file
    if not frases_file.exists():
        print(f"Erro: Arquivo '{frases_file}' não encontrado!")
        sys.exit(1)

    rec_dir = BASE_DIR / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = rec_dir / "manifest.json"

    manifest = {}
    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    # Lê frases (ignora comentários e linhas vazias)
    linhas = []
    with open(frases_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                pid, txt = line.split("|", 1)
                linhas.append((pid.strip(), txt.strip()))
            else:
                linhas.append((str(len(linhas) + 1), line))

    print(f"\n=== Gravador de Frases para Benchmark ({len(linhas)} frases encontradas) ===")
    print("Controles durante a gravação:")
    print("  [ENTER] Inicia gravação")
    print("  [ENTER] Para gravação")
    print("  Opções pós-áudio: [Enter]=Salvar | [r]=Regravar | [s]=Pular | [q]=Sair e salvar\n")

    sample_rate = 16000
    device_id = args.device

    for idx, (pid, expected_text) in enumerate(linhas, 1):
        wav_path = rec_dir / f"phrase_{int(pid):02d}.wav"
        ja_gravado = wav_path.exists() and str(pid) in manifest
        status_msg = " [JÁ GRAVADA]" if ja_gravado else ""

        while True:
            print("-" * 70)
            print(f"[{idx}/{len(linhas)}] Frase #{pid}{status_msg}:")
            print(f"  \"{expected_text}\"\n")

            if ja_gravado and not args.force:
                action = input("Pressione [Enter] para manter a gravação anterior, [r] para regravar ou [s] para pular: ").strip().lower()
                if action != 'r':
                    break

            input("👉 Pressione [ENTER] quando estiver pronto para FALAR...")
            print("🔴 GRAVANDO... Fale a frase agora. Pressione [ENTER] ao terminar.")

            recorded_chunks = []
            stop_recording = False

            def callback(indata, frames, time_info, status):
                if status:
                    pass
                recorded_chunks.append(indata.copy())

            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype='float32',
                device=device_id,
                callback=callback
            )

            with stream:
                input() # Aguarda o segundo enter do usuário
                stop_recording = True

            if not recorded_chunks:
                print("⚠️ Nenhum dado capturado. Tentando novamente...")
                continue

            audio_data = np.concatenate(recorded_chunks, axis=0).flatten()
            duracao = len(audio_data) / sample_rate
            peak = float(np.max(np.abs(audio_data)))
            rms = float(np.sqrt(np.mean(audio_data ** 2)))

            print(f"⏱️ Duração: {duracao:.2f}s | Volume Pico: {peak:.2f} | RMS: {rms:.4f}")

            if rms < 0.008:
                print("⚠️ AVISO: Áudio muito baixo! Verifique o microfone ou fale mais próximo.")
            elif peak > 0.98:
                print("⚠️ AVISO: Áudio saturou (estourou)! Fale um pouco mais longe.")
            else:
                print("✅ Nível de volume excelente!")

            pos = input("\n[Enter]=Confirmar e Próxima | [r]=Regravar | [s]=Pular | [q]=Sair: ").strip().lower()
            if pos == 'r':
                continue
            elif pos == 'q':
                print("Saindo do gravador...")
                return
            elif pos == 's':
                print("Pulando frase.")
                break
            else:
                # Salva o arquivo WAV
                sf.write(str(wav_path), audio_data, sample_rate, subtype='PCM_16')
                manifest[str(pid)] = {
                    "wav": str(wav_path),
                    "expected": expected_text,
                    "duration": duracao,
                    "rms": rms,
                    "peak": peak
                }
                with open(manifest_file, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2, ensure_ascii=False)
                print(f"💾 Salvo em: {wav_path}")
                break

    print(f"\n🎉 Concluído! {len(manifest)} frases registradas no manifest.")
    print("Agora execute: python asr_bench.py run")

# --- Motores de Reconhecimento ---

def download_parakeet_if_needed():
    """Baixa o modelo csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 se não existir"""
    from huggingface_hub import hf_hub_download
    model_dir = BASE_DIR / "models" / "sherpa-parakeet-v3"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    repo_id = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    files = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
    paths = {}
    
    print("\n🔍 Verificando modelo Parakeet TDT 0.6B v3 int8 (Sherpa-ONNX)...")
    for f in files:
        target = model_dir / f
        if not target.exists():
            print(f"  ⬇️ Baixando {f} do Hugging Face ({repo_id})...")
            downloaded = hf_hub_download(repo_id=repo_id, filename=f, local_dir=str(model_dir))
            paths[f] = downloaded
        else:
            paths[f] = str(target)
    print("✅ Modelo Parakeet TDT pronto!")
    return paths

def get_engine_sherpa_parakeet(threads: int = 4):
    import sherpa_onnx
    paths = download_parakeet_if_needed()
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=paths["encoder.int8.onnx"],
        decoder=paths["decoder.int8.onnx"],
        joiner=paths["joiner.int8.onnx"],
        tokens=paths["tokens.txt"],
        model_type="nemo_transducer",
        feature_dim=128,
        decoding_method="greedy_search",
        num_threads=threads,
        provider="cpu"
    )
    def transcribe(audio_path: str):
        import soundfile as sf
        samples, sr = sf.read(audio_path, dtype="float32")
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()
    return transcribe

def get_engine_faster_whisper(model_size: str, threads: int = 4, initial_prompt: str = ""):
    from faster_whisper import WhisperModel
    import soundfile as sf
    print(f"\n🔍 Carregando Faster-Whisper ({model_size}) em CPU int8 (threads={threads})...")
    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        download_root=str(BASE_DIR / "models" / "faster-whisper")
    )
    def transcribe(audio_path: str):
        samples, sr = sf.read(audio_path, dtype="float32")
        segments, info = model.transcribe(
            samples,
            language="pt",
            beam_size=2,
            initial_prompt=initial_prompt if initial_prompt else None,
            temperature=0.0
        )
        texts = [seg.text.strip() for seg in segments]
        return " ".join(texts).strip()
    return transcribe

# --- Execução do Benchmark ---
def cmd_run(args):
    manifest_file = BASE_DIR / "recordings" / "manifest.json"
    if not manifest_file.exists():
        print("Erro: Nenhum áudio gravado! Execute primeiro: python asr_bench.py record")
        sys.exit(1)

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not manifest:
        print("Erro: Manifest vazio.")
        sys.exit(1)

    vocab_text = ""
    vocab_file = Path(args.vocab)
    if not vocab_file.is_absolute():
        vocab_file = BASE_DIR / vocab_file
    if vocab_file.exists():
        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab_text = f.read().strip()

    requested_engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    threads = args.threads

    print(f"\n==================================================================")
    print(f"🚀 INICIANDO BENCHMARK ASR (Total de Áudios: {len(manifest)})")
    print(f"Motores selecionados: {', '.join(requested_engines)}")
    print(f"Threads de CPU: {threads}")
    print(f"Vocabulário Priming: {'Ativo (' + str(len(vocab_text.split())) + ' termos)' if vocab_text else 'Nenhum'}")
    print(f"==================================================================\n")

    engine_runners = {}
    for eng in requested_engines:
        try:
            use_vocab = "@vocab" in eng
            clean_eng = eng.replace("@vocab", "")
            
            if clean_eng == "sherpa:parakeet-v3":
                engine_runners[eng] = get_engine_sherpa_parakeet(threads=threads)
            elif clean_eng.startswith("fw:"):
                model_name = clean_eng.split(":", 1)[1]
                prompt = vocab_text if use_vocab else ""
                engine_runners[eng] = get_engine_faster_whisper(model_name, threads=threads, initial_prompt=prompt)
            else:
                print(f"⚠️ Motor desconhecido '{eng}', ignorando.")
        except Exception as e:
            print(f"❌ Falha ao carregar motor '{eng}': {e}")

    if not engine_runners:
        print("Nenhum motor disponível para executar.")
        sys.exit(1)

    import soundfile as sf
    import numpy as np

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detalhes_csv = results_dir / f"detalhes_{timestamp}.csv"
    resumo_csv = results_dir / f"resumo_{timestamp}.csv"

    detalhes_rows = []
    engine_stats = {eng: {
        "latencies": [],
        "durations": [],
        "rtfs": [],
        "wer_raw": [],
        "wer_no_accents": [],
        "exact_matches": 0,
        "total_items": 0
    } for eng in engine_runners}

    # Executa cada áudio em cada motor
    sorted_pids = sorted(manifest.keys(), key=lambda x: int(x) if x.isdigit() else x)
    for idx, pid in enumerate(sorted_pids, 1):
        item = manifest[pid]
        wav_file = item["wav"]
        expected = item["expected"]
        
        # Obtém duração real do wav
        audio_info = sf.info(wav_file)
        duration = audio_info.duration

        print(f"\n[{idx}/{len(sorted_pids)}] Áudio #{pid} ({duration:.2f}s): \"{expected}\"")

        for eng_name, transcribe_fn in engine_runners.items():
            t0 = time.perf_counter()
            try:
                hypothesis = transcribe_fn(wav_file)
            except Exception as ex:
                hypothesis = f"[ERRO: {ex}]"
            t1 = time.perf_counter()

            latency_ms = (t1 - t0) * 1000.0
            rtf = (t1 - t0) / duration if duration > 0 else 0.0

            wer_raw = calculate_wer(expected, hypothesis, remove_accents=False)
            wer_no_acc = calculate_wer(expected, hypothesis, remove_accents=True)
            exact = 1 if normalize_text(expected, True) == normalize_text(hypothesis, True) else 0

            stats = engine_stats[eng_name]
            stats["latencies"].append(latency_ms)
            stats["durations"].append(duration)
            stats["rtfs"].append(rtf)
            stats["wer_raw"].append(wer_raw)
            stats["wer_no_accents"].append(wer_no_acc)
            stats["exact_matches"] += exact
            stats["total_items"] += 1

            detalhes_rows.append({
                "pid": pid,
                "engine": eng_name,
                "expected": expected,
                "hypothesis": hypothesis,
                "latency_ms": f"{latency_ms:.1f}",
                "duration_s": f"{duration:.2f}",
                "rtf": f"{rtf:.3f}",
                "wer_raw": f"{wer_raw * 100:.1f}",
                "wer_no_accents": f"{wer_no_acc * 100:.1f}",
                "exact": exact
            })

            tag_exact = "🎯 100%" if exact else f"WER: {wer_no_acc * 100:.1f}%"
            print(f"  • {eng_name:<24} | Lat: {latency_ms:6.1f}ms | RTF: {rtf:5.3f}x | {tag_exact:<9} | \"{hypothesis}\"")

    # Grava detalhes.csv (separador ponto e vírgula para abrir direto no Excel brasileiro)
    with open(detalhes_csv, "w", encoding="utf-8-sig") as f:
        headers = ["pid", "engine", "expected", "hypothesis", "latency_ms", "duration_s", "rtf", "wer_raw", "wer_no_accents", "exact"]
        f.write(";".join(headers) + "\n")
        for r in detalhes_rows:
            line = ";".join([str(r[h]).replace(";", ",") for h in headers])
            f.write(line + "\n")

    # Resumo Comparativo
    print("\n" + "=" * 90)
    print("📊 RESULTADOS FINAIS DO BENCHMARK DE VOZ")
    print("=" * 90)
    print(f"{'Motor':<24} | {'WER (c/ acento)':<16} | {'WER (s/ acento)':<16} | {'Exatas %':<10} | {'Média (ms)':<11} | {'p95 (ms)':<10} | {'RTF Médio':<10}")
    print("-" * 90)

    resumo_rows = []
    for eng_name, s in engine_stats.items():
        if not s["latencies"]:
            continue
        avg_wer_raw = np.mean(s["wer_raw"]) * 100
        avg_wer_no_acc = np.mean(s["wer_no_accents"]) * 100
        exact_pct = (s["exact_matches"] / s["total_items"]) * 100
        avg_lat = np.mean(s["latencies"])
        p95_lat = np.percentile(s["latencies"], 95)
        avg_rtf = np.mean(s["rtfs"])

        print(f"{eng_name:<24} | {avg_wer_raw:14.2f}% | {avg_wer_no_acc:14.2f}% | {exact_pct:8.1f}% | {avg_lat:9.1f}ms | {p95_lat:8.1f}ms | {avg_rtf:8.3f}x")

        resumo_rows.append({
            "engine": eng_name,
            "wer_raw": f"{avg_wer_raw:.2f}%",
            "wer_no_accents": f"{avg_wer_no_acc:.2f}%",
            "exact_pct": f"{exact_pct:.1f}%",
            "avg_latency_ms": f"{avg_lat:.1f}",
            "p95_latency_ms": f"{p95_lat:.1f}",
            "avg_rtf": f"{avg_rtf:.3f}"
        })

    with open(resumo_csv, "w", encoding="utf-8-sig") as f:
        headers = ["engine", "wer_raw", "wer_no_accents", "exact_pct", "avg_latency_ms", "p95_latency_ms", "avg_rtf"]
        f.write(";".join(headers) + "\n")
        for r in resumo_rows:
            line = ";".join([str(r[h]) for h in headers])
            f.write(line + "\n")

    print("-" * 90)
    print(f"📁 Relatório detalhado salvo em: {detalhes_csv}")
    print(f"📁 Resumo geral salvo em:        {resumo_csv}")
    print("=" * 90)

def main():
    parser = argparse.ArgumentParser(description="Benchmark ASR para Português (Ryzen 5 5600GT)")
    subparsers = parser.add_subparsers(dest="command", help="Comando a executar")

    # devices
    subparsers.add_parser("devices", help="Lista dispositivos de entrada de áudio (microfones)")

    # record
    p_rec = subparsers.add_parser("record", help="Grava interativamente as frases do benchmark")
    p_rec.add_argument("--device", type=int, default=None, help="Índice do microfone")
    p_rec.add_argument("--frases", type=str, default="frases.txt", help="Caminho para frases.txt")
    p_rec.add_argument("--force", action="store_true", help="Força regravar frases já gravadas")

    # run
    p_run = subparsers.add_parser("run", help="Executa o benchmark sobre as frases gravadas")
    p_run.add_argument("--engines", type=str, default="sherpa:parakeet-v3,fw:small,fw:large-v3-turbo,fw:large-v3-turbo@vocab", help="Motores separados por vírgula")
    p_run.add_argument("--threads", type=int, default=4, help="Número de threads de CPU")
    p_run.add_argument("--vocab", type=str, default="vocab.txt", help="Arquivo de vocabulário para priming")

    args = parser.parse_args()
    if args.command == "devices":
        cmd_devices(args)
    elif args.command == "record":
        cmd_record(args)
    elif args.command == "run":
        cmd_run(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
