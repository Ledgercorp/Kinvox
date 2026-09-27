import { useEffect, useRef, useState } from 'react'
import { startRecording, wavDuration } from '../audio.js'

// Record button with timer, level meter, auto-stop at maxSeconds and a playback preview.
export default function Recorder({ minSeconds = 0, maxSeconds = 30, onRecorded, disabled }) {
  const [state, setState] = useState('idle') // idle | recording | done
  const [elapsed, setElapsed] = useState(0)
  const [level, setLevel] = useState(0)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [error, setError] = useState(null)
  const rec = useRef(null)
  const timer = useRef(null)
  const started = useRef(0)
  const onRecordedRef = useRef(onRecorded)
  onRecordedRef.current = onRecorded

  useEffect(() => () => {
    clearInterval(timer.current)
    rec.current?.stop()
  }, [])
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl])

  async function start() {
    setError(null)
    try {
      rec.current = await startRecording((peak) => setLevel(peak))
    } catch (e) {
      setError('Microphone unavailable. Allow mic access in your browser settings.')
      return
    }
    started.current = Date.now()
    setElapsed(0)
    setState('recording')
    timer.current = setInterval(() => {
      const s = (Date.now() - started.current) / 1000
      setElapsed(s)
      if (s >= maxSeconds) stop()
    }, 100)
  }

  async function stop() {
    clearInterval(timer.current)
    const r = rec.current
    rec.current = null
    if (!r) return
    const wav = await r.stop()
    setLevel(0)
    setState('done')
    setPreviewUrl(URL.createObjectURL(wav))
    onRecordedRef.current(wav, wavDuration(wav))
  }

  const tooShort = state === 'recording' && elapsed < minSeconds
  const pct = Math.min(100, (elapsed / maxSeconds) * 100)

  return (
    <div className="recorder">
      {state === 'recording' ? (
        <button className="rec-btn recording" onClick={stop} disabled={tooShort}>
          <span className="dot" /> {tooShort ? `Keep going… ${Math.ceil(minSeconds - elapsed)}s` : 'Stop'}
        </button>
      ) : (
        <button className="rec-btn" onClick={start} disabled={disabled}>
          <span className="dot" /> {state === 'done' ? 'Record again' : 'Start recording'}
        </button>
      )}
      {state === 'recording' && (
        <div className="rec-meta">
          <div className="progress">
            <div style={{ width: `${pct}%` }} className={elapsed >= minSeconds ? 'ok' : ''} />
            {minSeconds > 0 && <span className="min-mark" style={{ left: `${(minSeconds / maxSeconds) * 100}%` }} />}
          </div>
          <div className="row between small">
            <span>{elapsed.toFixed(1)}s / {maxSeconds}s</span>
            <span className="level"><span style={{ width: `${Math.min(100, level * 140)}%` }} /></span>
          </div>
        </div>
      )}
      {state === 'done' && previewUrl && <audio controls src={previewUrl} className="preview" />}
      {error && <p className="error">{error}</p>}
    </div>
  )
}
