import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../App.jsx'
import Recorder from '../components/Recorder.jsx'

export default function Enroll() {
  const { user, refresh } = useAuth()
  const [phrase, setPhrase] = useState(null)
  const [consent, setConsent] = useState(false)
  const [clip, setClip] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [done, setDone] = useState(null)
  const [password, setPassword] = useState('')

  useEffect(() => {
    api.get('/voiceprints/consent-phrase').then(setPhrase)
  }, [])

  async function submit() {
    setBusy(true)
    setError(null)
    const fd = new FormData()
    fd.append('audio', clip, 'enroll.wav')
    fd.append('consent', 'true')
    if (user.enrolled) fd.append('password', password)
    try {
      setDone(await api.post('/voiceprints/enroll', fd))
      await refresh()
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  if (!user.family_id)
    return <div className="card narrow"><p>Create or join a family first. <Link to="/">Go home</Link></p></div>
  if (user.member_status !== 'active')
    return <div className="card narrow"><p>Your family owner needs to approve you before you can record a voiceprint. <Link to="/">Go home</Link></p></div>

  if (done)
    return (
      <div className="card narrow center">
        <div className="big-emoji">✅</div>
        <h2>Voiceprint saved</h2>
        <p className="muted">
          We captured {done.speech_seconds.toFixed(1)}s of speech. Your family can now check calls that claim to be you.
          The recording itself was not stored.
        </p>
        <Link to="/" className="button primary">Invite your family</Link>
      </div>
    )

  return (
    <div className="card narrow">
      <h2>{user.enrolled ? 'Re-record your voiceprint' : 'Record your voiceprint'}</h2>
      <ol className="steps">
        <li>Find a quiet spot and hold the phone like a call.</li>
        <li>Tap record and read the phrase below at a normal pace ({phrase?.min_seconds ?? 10}–{phrase?.max_seconds ?? 15} seconds).</li>
      </ol>
      <blockquote className="phrase">{phrase ? phrase.phrase : '…'}</blockquote>

      <label className="check">
        <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
        <span>
          I consent to Kinvox creating and storing a voiceprint from this recording, used only so my family can
          verify calls from me. I can delete it at any time.
        </span>
      </label>

      <Recorder
        minSeconds={phrase?.min_seconds ?? 10}
        maxSeconds={phrase?.max_seconds ?? 15}
        disabled={!consent}
        onRecorded={(wav) => setClip(wav)}
      />

      {user.enrolled && (
        <label>
          Your password (required to replace your voiceprint)
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" />
        </label>
      )}
      {error && <p className="error">{error}</p>}
      <button className="primary big" disabled={!clip || !consent || busy || (user.enrolled && !password)} onClick={submit}>
        {busy ? 'Creating voiceprint…' : 'Save voiceprint'}
      </button>
      {user.enrolled && <DeleteVoiceprint onDeleted={refresh} />}
    </div>
  )
}

function DeleteVoiceprint({ onDeleted }) {
  async function del() {
    if (!confirm('Delete your voiceprint? Family members will no longer be able to voice-check calls from you.')) return
    await api.del('/voiceprints/me')
    await onDeleted()
  }
  return (
    <p className="small center">
      <button className="link danger" onClick={del}>Delete my voiceprint</button>
    </p>
  )
}
