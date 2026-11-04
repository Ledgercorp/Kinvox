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
  const [session, setSession] = useState(null)
  const [checkMode, setCheckMode] = useState('quick')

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
      if (session) setSession(await api.get(`/challenge-sessions/${session.session_id}`))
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
        <p className="muted small">
          Three ways to check, strongest first. Only the first one proves anything; the other two help you decide.
        </p>
        <label>
          Who does the caller claim to be?
          <select value={claimed} onChange={(e) => { setClaimed(e.target.value); setResult(null) }}>
            <option value="">Choose a family member…</option>
            {others.map((m) => (
              <option key={m.id} value={m.id} disabled={!m.enrolled && !m.has_passkey}>
                {m.display_name}{m.enrolled || m.has_passkey ? '' : ' (no voiceprint or device, use PIN)'}
              </option>
            ))}
          </select>
        </label>
        {others.length === 0 && <p className="small muted">No other family members yet. Invite them from the home screen.</p>}

        {target && <DeviceConfirm target={target} />}

        {target && target.enrolled && (
          <div className="path b stack">
            <span className="path-label">Path B · voice check (a signal, not proof)</span>
            <div className="tabs small" data-testid="check-mode">
              <button className={checkMode === 'quick' ? 'active' : ''} onClick={() => { setCheckMode('quick'); setSession(null); setChallenge(null) }}>Quick check</button>
              <button className={checkMode === 'strong' ? 'active' : ''} onClick={() => { setCheckMode('strong'); setSession(null); setChallenge(null) }}>Strong check (4 steps)</button>
            </div>
            {checkMode === 'quick'
              ? <Challenge claimed={claimed} challenge={challenge} onChallenge={setChallenge} />
              : <StrongCheck claimed={claimed} session={session} onSession={(s) => { setSession(s); setChallenge(s ? currentStep(s) : null) }} />}
            <div className="tabs">
              <button className={mode === 'record' ? 'active' : ''} onClick={() => { setMode('record'); setClip(null) }}>Record</button>
              <button className={mode === 'upload' ? 'active' : ''} onClick={() => { setMode('upload'); setClip(null) }}>Upload a clip</button>
            </div>
            {mode === 'record' ? (
              <>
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
              {busy ? 'Comparing voices…' : `Does this sound like ${target.display_name}?`}
            </button>
          </div>
        )}
        {target && !target.enrolled && <p className="small muted">{target.display_name} has no voiceprint, so there is no voice check for them.</p>}
      </div>

      {result && <Result result={result} />}
      <PinFallback hasPin={family.has_pin} name={target?.display_name} />
    </div>
  )
}

const CALL_CONTEXTS = [
  { value: 'phone_call', label: 'A phone call' },
  { value: 'urgent_request', label: 'An urgent request' },
  { value: 'money_request', label: 'Money or gift-card request' },
  { value: 'sensitive_info', label: 'Request for private information' },
]

// Path A: ask the claimed person's registered device to sign a challenge bound to this request.
// The outcome is either CRYPTOGRAPHICALLY CONFIRMED or nothing; it is never blended with the voice score.
function DeviceConfirm({ target }) {
  const [vr, setVr] = useState(null)
  const [context, setContext] = useState('phone_call')
  const [error, setError] = useState(null)
  const [left, setLeft] = useState(0)
  useEffect(() => { setVr(null); setError(null) }, [target.id])
  useEffect(() => {
    if (!vr || !['REQUESTED', 'DELIVERED'].includes(vr.status)) return
    const poll = async () => {
      try { setVr(await api.get(`/verification-requests/${vr.id}`)) } catch (e) { setError(e.message) }
    }
    const tick = () => setLeft(Math.max(0, Math.round((new Date(vr.expires_at) - Date.now()) / 1000)))
    tick()
    const p = setInterval(poll, 2000)
    const t = setInterval(tick, 1000)
    return () => { clearInterval(p); clearInterval(t) }
  }, [vr])

  async function ask() {
    setError(null)
    try {
      setVr(await api.post('/verification-requests', { claimed_user_id: target.id, interaction_context: context }))
    } catch (e) {
      setError(e.message)
    }
  }
  async function cancel() {
    try { setVr(await api.post(`/verification-requests/${vr.id}/cancel`)) } catch (e) { setError(e.message) }
  }

  const name = target.display_name
  return (
    <div className="path a stack" data-testid="device-confirm">
      <span className="path-label">Path A · confirm on their device (proof)</span>
      {!target.has_passkey && (
        <p className="small muted">{name} hasn't added a trusted device yet. Once they do, you can ask their phone to confirm it's them. Until then use the checks below.</p>
      )}
      {target.has_passkey && !vr && (
        <>
          <p className="small">Ask {name} to confirm this specific interaction using their passkey. A passkey proves their registered credential answered, not who is speaking on the phone.</p>
          <label className="small">
            What are you checking?
            <select value={context} onChange={(e) => setContext(e.target.value)}>
              {CALL_CONTEXTS.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </label>
          <button className="primary" onClick={ask}>Ask {name} to confirm on their device</button>
        </>
      )}
      {vr && vr.status === 'VERIFIED' && (
        <div className="confirmed" data-status="VERIFIED">
          <span className="path-label">Cryptographically confirmed</span>
          <h2>✅ {name}'s device confirmed this request</h2>
          <p className="small">
            {name}'s registered passkey{vr.result?.credential_nickname ? ` ("${vr.result.credential_nickname}")` : ''} signed a one-time
            challenge for this request at {new Date(vr.result?.verified_at || Date.now()).toLocaleTimeString()}.
            The passkey required local device verification for this interaction. It does not prove who is speaking on the phone, so if the request is unusual, hang up and call back on a trusted number.
          </p>
          <button className="link small" onClick={ask}>Ask again</button>
        </div>
      )}
      {vr && ['REQUESTED', 'DELIVERED'].includes(vr.status) && (
        <div className="row between" data-status={vr.status}>
          <span className="small">{vr.status === 'REQUESTED' ? `Sending to ${name}'s devices…` : `Waiting for ${name} to confirm on their device`} · {left}s left</span>
          <button className="link small" onClick={cancel}>Cancel</button>
        </div>
      )}
      {vr && ['RESPONDED', 'EXPIRED', 'CANCELLED'].includes(vr.status) && (
        <div className="not-confirmed" data-status={vr.status}>
          <strong>Not confirmed.</strong>{' '}
          <span className="small">
            {vr.status === 'EXPIRED' && `${name} didn't confirm in time. That does not mean the caller is fake, but it means you have no proof.`}
            {vr.status === 'CANCELLED' && 'You cancelled the request.'}
            {vr.status === 'RESPONDED' && (vr.result?.reason === 'denied_by_target'
              ? 'Their signed-in Kinvox account denied the request. This is not passkey-attested proof, but the caller is not verified. Hang up and call back on a trusted number.'
              : `The response from ${name}'s device could not be verified. Treat this as unconfirmed.`)}
          </span>{' '}
          <button className="link small" onClick={ask}>Ask again</button>
        </div>
      )}
      {error && <p className="error small">{error}</p>}
    </div>
  )
}

const currentStep = (s) => {
  const st = s.steps.find((x) => x.challenge_id)
  return st ? { challenge_id: st.challenge_id, expires_at: s.expires_at, phrase: st.prompt } : null
}

const STEP_ICON = { passed: '✅', failed: '❌', asr_failed: '❔', unavailable: '❔', expired: '⌛', pending: '🎙️', not_issued: '·' }

// Strong Check: four steps of different kinds (phrase, reversed words, numbers, a sum). One recording per
// step; every step must pass. Response times are recorded for study, they do not affect the result.
function StrongCheck({ claimed, session, onSession }) {
  const [error, setError] = useState(null)
  async function start() {
    setError(null)
    try { onSession(await api.post('/challenge-sessions', { claimed_user_id: claimed, mode: 'strong' })) } catch (e) { setError(e.message) }
  }
  async function next() {
    setError(null)
    try { onSession(await api.post(`/challenge-sessions/${session.session_id}/next`)) } catch (e) { setError(e.message) }
  }
  if (!session) {
    return (
      <div className="challenge">
        <p className="small">Four short things for the caller to do, one recording each. A scripted relay stumbles; a live person doesn't.</p>
        <button onClick={start}>Start strong check</button>
        {error && <p className="error small">{error}</p>}
      </div>
    )
  }
  const cur = session.steps.find((x) => x.challenge_id)
  const nextIdx = session.status === 'open' && !cur ? session.result?.next_step : null
  const reissue = nextIdx != null && ['asr_failed', 'unavailable'].includes(session.steps[nextIdx]?.status)
  return (
    <div className="challenge" data-testid="strong-check" data-status={session.status}>
      <ol className="steps small">
        {session.steps.map((st) => (
          <li key={st.index} data-step-status={st.status}>
            {STEP_ICON[st.status] || '·'} {st.prompt || `Step ${st.index + 1}`}
            {st.transcript != null && <span className="muted"> — heard: "{st.transcript}"</span>}
            {st.latency_seconds != null && <span className="muted"> · {st.latency_seconds}s</span>}
          </li>
        ))}
      </ol>
      {cur && <p className="small"><strong>Step {cur.index + 1} of {session.steps.length}:</strong> {cur.prompt}. Record their answer, then check.</p>}
      {nextIdx != null && <button onClick={next}>{reissue ? "Couldn't judge that one, ask again" : 'Next step'}</button>}
      {session.status === 'passed' && <p className="ok-text small"><strong>Strong check passed:</strong> {session.result.steps_passed}/{session.result.steps_total} steps. This is a liveness signal, not proof; a live-operated voice clone can pass it.</p>}
      {session.status === 'failed' && <p className="error small"><strong>Strong check failed:</strong> {session.result.reasons.join('; ')}. Treat the call as unverified.</p>}
      {session.status === 'expired' && <p className="small"><strong>Strong check {session.status}.</strong> {session.result?.reasons?.join('; ')} <button className="link small" onClick={start}>Start again</button></p>}
      {error && <p className="error small">{error}</p>}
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
    <div className="card pin-card path c">
      <span className="path-label">Path C · human fallback</span>
      <h3>Hang up and call back, or ask for the family PIN</h3>
      <p className="muted small">
        The safest move is always the same: hang up and call {name || 'them'} on the number you already have.
      </p>
      {hasPin ? (
        <>
          <p className="muted small">
            Ask {name || 'the caller'} for the family PIN or passphrase, then type what they say to check it.
            Anyone who knows the PIN can pass this check.
          </p>
          <form onSubmit={check} className="row">
            <input placeholder="PIN they said" value={pin} maxLength={48}
              onChange={(e) => { setPin(e.target.value); setRes(null) }} required />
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
