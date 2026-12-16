import sys
import soundfile as sf
from faster_whisper import WhisperModel

src = "/data/jobs/e40bd20f082d47069a251e76e5a13e8e/work/vocals.wav"
data, sr = sf.read(src, dtype="float32", start=0, frames=int(60 * 16000))
slice_path = "/tmp/slice60.wav"
sf.write(slice_path, data, sr)
print(f"slice {len(data)/sr:.1f}s sr={sr}", flush=True)

model_size, language = sys.argv[1], (sys.argv[2] or None)
m = WhisperModel(model_size, device="cpu", compute_type="int8",
                 download_root="/models/whisper", local_files_only=True, cpu_threads=8)
kw = {}
if language:
    kw["language"] = language
segs, info = m.transcribe(slice_path, task="transcribe", beam_size=5, word_timestamps=False,
                          vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                          condition_on_previous_text=False, log_prob_threshold=None,
                          no_speech_threshold=0.6, **kw)
print(f"=== {model_size} lang={language or 'auto'} -> {info.language} p={info.language_probability:.2f} ===", flush=True)
n = 0
for s in segs:
    n += 1
    print(f"[{s.start:6.2f}-{s.end:6.2f}] lp={s.avg_logprob:+.2f} :: {s.text.strip()}", flush=True)
print(f"SEGMENTS {n}", flush=True)
