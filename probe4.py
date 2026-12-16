import sys, time
from faster_whisper import WhisperModel

src = sys.argv[1]
model_size = sys.argv[2]
language = sys.argv[3] or None
t0 = time.time()
m = WhisperModel(model_size, device="cpu", compute_type="int8",
                 download_root="/models/whisper", local_files_only=True, cpu_threads=8)
print(f"model loaded {time.time()-t0:.1f}s", flush=True)
kw = {"language": language} if language else {}
segs, info = m.transcribe(src, task="transcribe", beam_size=5, word_timestamps=False,
                          vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                          condition_on_previous_text=False, no_speech_threshold=0.6, **kw)
print(f"lang={info.language} p={info.language_probability:.2f}", flush=True)
n = 0
for s in segs:
    n += 1
    print(f"[{s.start:7.2f}-{s.end:7.2f}] lp={s.avg_logprob:+.2f} cr={s.compression_ratio:.2f} :: {s.text.strip()}", flush=True)
print(f"SEGMENTS {n} elapsed {time.time()-t0:.1f}s", flush=True)
