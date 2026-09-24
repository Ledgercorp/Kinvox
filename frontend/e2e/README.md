
`strong_check.cjs` drives the Strong Check (challenge protocol v2) against a live API with the
real local ASR (sherpa-onnx Whisper). The "caller" is a Coqui VCTK VITS voice reading the
correct answers (numbers spelt out), uploaded as clips; `TTS_HELPER` points at a helper that
loads the model once and reads `text<TAB>out.wav` lines on stdin (see the header of the
script). It runs one cooperative session and one with a deliberately wrong reversed-words
answer. It exercises the session protocol, the step scorer and the UI, not the speaker or
anti-spoof models.

```
ENROLL_WAV=/path/to/12s_speech.wav TTS_HELPER=/path/to/say_server.py NODE_PATH=$(npm root -g) node e2e/strong_check.cjs
```
