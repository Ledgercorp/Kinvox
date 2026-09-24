"""Long-running TTS helper for the browser E2E: reads "text<TAB>out.wav[<TAB>speaker]" lines on stdin,
writes the clip, prints "done <out>". Coqui VCTK VITS; numbers spelt out (no digits in its vocabulary)."""
import glob
import sys

import numpy as np
import soundfile as sf
from TTS.api import TTS

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def words(t):
    o = []
    for w in t.replace(",", " ").split():
        if w.isdigit():
            n = int(w)
            o.append(ONES[n] if n < 20 else TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10]))
        else:
            o.append(w)
    return " ".join(o)


d = "/home/user/tts_models/x/tts_models--en--vctk--vits"
tts = TTS(model_path=glob.glob(d + "/**/model_file.pth", recursive=True)[0], config_path=glob.glob(d + "/**/config.json", recursive=True)[0], progress_bar=False)
print("ready", flush=True)
for line in sys.stdin:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        continue
    text, out = parts[0], parts[1]
    speaker = parts[2] if len(parts) > 2 else "p243"
    spoken = words(text)
    wav = np.asarray(tts.tts(f"Okay, sure. {spoken}. {spoken}. Is that all you need?", speaker=speaker), dtype=np.float32)
    sf.write(out, wav / (np.max(np.abs(wav)) or 1) * 0.8, tts.synthesizer.output_sample_rate)
    print(f"done {out} {len(wav) / tts.synthesizer.output_sample_rate:.1f}", flush=True)
