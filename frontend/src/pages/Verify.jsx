import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api.js'
import { fileToWav, wavDuration } from '../audio.js'
import { useAuth } from '../App.jsx'
import Recorder from '../components/Recorder.jsx'
import Result from '../components/Result.jsx'

export default function Verify() {
  const { user } = useAuth()
  const [params] = useSearchParams()
  const [family, setFamily] = useState(null)
  const [claimed, setClaimed] = useState(params.get('member') || '')
  const [mode, setMode] = useState('record')
  const [clip, setClip] = useState(null)
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.get('/families/me').then(setFamily).catch((e) => setError(e.message))
  }, [])

  const others = family?.members.filter((m) => m.id !== user.id) ?? []
  const target = others.find((m) => m.id === claimed)

  async function onFile(e) {
    const file = e.target.files[0]
    setClip(null)
    setError(null)
    if (!file) return
    try {
      const wav = await fileToWav(file)
      setClip({ wav, seconds: wavDuration(wav), name: file.name })
    } catch {
      setError("Couldn't read that file. Try a WAV, MP3 or M4A recording.")
    }
  }

  async function check() {
    setBusy(true)
    setError(null)
    setResult(null)
    const fd = new FormData()
    fd.append('claimed_user_id', claimed)
    fd.append('audio', clip.wav, 'clip.wav')
    try {
      setResult(await api.post('/verify', fd))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  if (!family) return error ? <p className="error">{error}</p> : <p className="muted">Loading…</p>

  return (
    <div className="stack gap-lg">
      <div className="card">
        <h2>Check a call</h2>
        <label>
          Who does the caller claim to be?
          <select value={claimed} onChange={(e) => { setClaimed(e.target.value); setResult(null) }}>
            <option value="">Choose a family member…</option>
            {others.map((m) => (
              <option key={m.id} value={m.id} disabled={!m.enrolled}>
                {m.display_name}{m.enrolled ? '' : ' (no voiceprint, use PIN)'}
              </option>
            ))}
          </select>
        </label>
        {others.length === 0 && <p className="small muted">No other family members yet. Invite them from the home screen.</p>}

        {target && (
          <>
            <div className="tabs">
              <button className={mode === 'record' ? 'active' : ''} onClick={() => { setMode('record'); setClip(null) }}>Record</button>
              <button className={mode === 'upload' ? 'active' : ''} onClick={() => { setMode('upload'); setClip(null) }}>Upload a clip</button>
            </div>
            {mode === 'record' ? (
              <>
                <Challenge />
                <p className="small muted">Put the call on speaker and record at least 5 seconds of them talking.</p>
                <Recorder minSeconds={5} maxSeconds={60} onRecorded={(wav, seconds) => setClip({ wav, seconds })} />
              </>
            ) : (
              <>
                <p className="small muted">Voicemail, voice note or call recording. At least a few seconds of speech.</p>
                <input type="file" accept="audio/*,video/mp4" onChange={onFile} />
                {clip && <p className="small">{clip.name}: {clip.seconds.toFixed(1)}s</p>}
              </>
            )}
            {error && <p className="error">{error}</p>}
            <button className="primary big" disabled={!clip || busy} onClick={check}>
              {busy ? 'Comparing voices…' : `Is this really ${target.display_name}?`}
            </button>
          </>
        )}
      </div>

      {result && <Result result={result} />}
      <PinFallback hasPin={family.has_pin} name={target?.display_name} />
    </div>
  )
}

function PinFallback({ hasPin, name }) {
  const [pin, setPin] = useState('')
  const [res, setRes] = useState(null)
  const [error, setError] = useState(null)

  async function check(e) {
    e.preventDefault()
    setError(null)
    setRes(null)
    try {
      setRes(await api.post('/families/me/pin/check', { pin }))
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="card pin-card">
      <h3>🔢 Backup: ask for the family PIN</h3>
      {hasPin ? (
        <>
          <p className="muted small">
            Ask {name || 'the caller'} for the family PIN. A real family member knows it; a scammer with a cloned voice
            won't. Type what they say to check it.
          </p>
          <form onSubmit={check} className="row">
            <input inputMode="numeric" placeholder="PIN they said" value={pin} maxLength={8}
              onChange={(e) => { setPin(e.target.value.replace(/\D/g, '')); setRes(null) }} required pattern="\d{4,8}" />
            <button>Check PIN</button>
          </form>
          {res && (
            <p className={res.match ? 'ok-text' : 'error'}>
              {res.match ? '✅ Correct PIN.' : `❌ Wrong PIN. ${res.attempts_remaining} tries left.`}
            </p>
          )}
          {error && <p className="error">{error}</p>}
        </>
      ) : (
        <p className="muted small">Your family hasn't set a PIN yet. The family owner can set one on the home screen.</p>
      )}
    </div>
  )
}

const WORDS = ['orange', 'river', 'pancake', 'violin', 'tiger', 'window', 'garden', 'rocket', 'pepper', 'marble',
  'yellow', 'bridge', 'cactus', 'lantern', 'meadow', 'pencil', 'silver', 'turtle', 'blanket', 'canyon']

function makeChallenge() {
  const pick = () => WORDS[Math.floor(Math.random() * WORDS.length)]
  let a = pick(), b = pick()
  while (b === a) b = pick()
  return `${a} ${b} ${10 + Math.floor(Math.random() * 90)}`
}

// Replay defence we can offer today: a phrase the caller couldn't have pre-recorded.
// The person checking judges whether it was said; the app does not verify the words.
function Challenge() {
  const [phrase, setPhrase] = useState(makeChallenge)
  return (
    <div className="challenge">
      <p className="small">
        <strong>Ask them to repeat:</strong> <span className="challenge-phrase">"{phrase}"</span>{' '}
        <button className="link small" onClick={() => setPhrase(makeChallenge())}>new phrase</button>
      </p>
      <p className="small muted">
        A pre-recorded message can't say words you just made up. If they dodge it or pause oddly, be suspicious.
      </p>
    </div>
  )
}
