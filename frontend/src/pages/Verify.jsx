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
  const [challenge, setChallenge] = useState(null)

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
    if (challenge) fd.append('challenge_id', challenge.challenge_id)
    try {
      setResult(await api.post('/verify', fd))
      setChallenge(null)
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
                <Challenge claimed={claimed} challenge={challenge} onChallenge={setChallenge} />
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

// A fresh phrase from the server for each check. The recording is transcribed and compared to it: a
// prerecorded clip cannot contain words chosen seconds ago. A real-time voice clone can, so this is one
// signal among several, not proof.
function Challenge({ claimed, challenge, onChallenge }) {
  const [error, setError] = useState(null)
  const [left, setLeft] = useState(0)
  useEffect(() => {
    if (!challenge) return
    const tick = () => setLeft(Math.max(0, Math.round((new Date(challenge.expires_at) - Date.now()) / 1000)))
    tick()
    const t = setInterval(tick, 1000)
    return () => clearInterval(t)
  }, [challenge])
  async function fresh() {
    setError(null)
    try {
      onChallenge(await api.post(`/challenges?claimed_user_id=${claimed}`))
    } catch (e) {
      setError(e.message)
    }
  }
  return (
    <div className="challenge">
      {challenge && left > 0 ? (
        <>
          <p className="small">
            <strong>Ask them to say:</strong> <span className="challenge-phrase">"{challenge.phrase}"</span>{' '}
            <button className="link small" onClick={fresh}>new phrase</button>
          </p>
          <p className="small muted">Expires in {left}s. Record them saying it, then check. We listen for the phrase.</p>
        </>
      ) : (
        <>
          <p className="small">{challenge ? 'That phrase expired. ' : ''}Get a phrase for the caller to repeat. A pre-recorded message can't say words you just made up.</p>
          <button onClick={fresh}>Get a phrase</button>
        </>
      )}
      {error && <p className="error small">{error}</p>}
    </div>
  )
}
