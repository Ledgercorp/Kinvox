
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

`product_matrix.cjs` is the full-product matrix with **real models and Postgres**: account and
family creation, invite, pending applicant blocked, leaked link, owner approval by typed name,
enrolment and re-enrolment (password), genuine / impostor / clone checks with the challenge
phrase (a YourTTS clone speaking the phrase in the enrolled voice), challenge reuse / unknown /
expiry, degraded and too-short audio, family PIN rules and lockout, invite revocation,
voiceprint deletion. It needs local audio fixtures (`FIXTURES=` directory with `alice_mic.wav`,
`bob_mic.wav`, `bob_genuine.wav`, `bob_phone.wav`, `bob_noisy.wav`, `stranger.wav`,
`ai_voice.wav`, `short.wav`) and the TTS environment for the clone; audio is not committed.
