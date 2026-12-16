import sys, json
from faster_whisper import WhisperModel
audio_path = sys.argv[1]
model_size = sys.argv[2] if len(sys.argv) > 2 else "small"
m = WhisperModel(model_size, device="cpu", compute_type="int8",
                 download_root="/models/whisper", local_files_only=True, cpu_threads=8)
segs, info = m.transcribe(audio_path, task="transcribe", beam_size=5,
                          word_timestamps=False, vad_filter=True,
                          vad_parameters={"min_silence_duration_ms": 300},
                          condition_on_previous_text=False,
                          log_prob_threshold=None, no_speech_threshold=0.6)
print("LANG", info.language, info.language_probability, file=sys.stderr)
n = 0
for s in segs:
    n += 1
    print(f"[{s.start:7.2f}-{s.end:7.2f}] lp={s.avg_logprob:+.2f} nsp={s.no_speech_prob:.2f} :: {s.text.strip()}")
print("TOTAL_SEGMENTS", n, file=sys.stderr)
