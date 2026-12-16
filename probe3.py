import sys, time
import soundfile as sf
from faster_whisper import WhisperModel

model_size = sys.argv[1]
language = sys.argv[2] or None
src = "/data/jobs/e40bd20f082d47069a251e76e5a13e8e/work/vocals.wav"
t0 = time.time()
data, sr = sf.read(src, dtype="float32", start=int(60*16000), frames=int(40*16000))
sf.write("/tmp/slice40.wav", data, sr)
print(f"slice {len(data)/sr:.1f}s", flush=True)
m = WhisperModel(model_size, device="cpu", compute_type="int8",
                 download_root="/models/whisper", local_files_only=True, cpu_threads=8)
print(f"model loaded {time.time()-t0:.1f}s", flush=True)
kw = {"language": language} if language else {}
segs, info = m.transcribe("/tmp/slice40.wav", task="transcribe", beam_size=5,
                          word_timestamps=False, vad_filter=True,
                          vad_parameters={"min_silence_duration_ms": 300},
                          condition_on_previous_text=False, no_speech_threshold=0.6, **kw)
print(f"lang={info.language} p={info.language_probability:.2f} started {time.time()-t0:.1f}s", flush=True)
n = 0
for s in segs:
    n += 1
    print(f"[{60+s.start:6.2f}-{60+s.end:6.2f}] lp={s.avg_logprob:+.2f} cr={s.compression_ratio:.2f} :: {s.text.strip()}", flush=True)
print(f"SEGMENTS {n} total {time.time()-t0:.1f}s", flush=True)
