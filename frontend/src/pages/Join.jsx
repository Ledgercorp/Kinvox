import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../App.jsx'

// Invite landing page. Tap 1 = opening the link, tap 2 = the Join button.
export default function Join() {
  const { token } = useParams()
  const { user, signIn, refresh } = useAuth()
  const nav = useNavigate()
  const [invite, setInvite] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const [form, setForm] = useState({ display_name: '', email: '', password: '' })
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })

  useEffect(() => {
    api.get(`/invites/${token}`).then(setInvite).catch((e) => setError(e.message))
  }, [token])

  async function join(e) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      if (user) {
        await api.post(`/invites/${token}/accept`)
        await refresh()
      } else {
        signIn(await api.post('/auth/signup', { ...form, invite_token: token }))
      }
      nav('/')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (error && !invite)
    return (
      <div className="card narrow center">
        <h2>Invite not found</h2>
        <p className="muted">{error} Ask your family member to send a fresh link.</p>
      </div>
    )
  if (!invite) return <p className="muted">Loading invite…</p>

  return (
    <div className="card narrow">
      <div className="hero center">
        <div className="big-emoji">👪</div>
        <h1>Join {invite.family_name}</h1>
        <p className="muted">
          {invite.invited_by} invited you{invite.intended_name ? ` (${invite.intended_name})` : ''} to Kinvox so your family can tell real calls from AI voice clones.
          {invite.member_count > 1 && ` ${invite.member_count} members already joined.`} The family owner will confirm who you are before you can record your voice.
        </p>
      </div>
      <form onSubmit={join} className="stack">
        {!user && (
          <>
            <label>Your name<input value={form.display_name} onChange={set('display_name')} required autoFocus autoComplete="given-name" /></label>
            <label>Email<input type="email" value={form.email} onChange={set('email')} required autoComplete="email" /></label>
            <label>Password<input type="password" value={form.password} onChange={set('password')} required minLength={8} autoComplete="new-password" /></label>
          </>
        )}
        {error && <p className="error">{error}</p>}
        <button className="primary big" disabled={busy}>
          {busy ? 'Joining…' : `Join ${invite.family_name}`}
        </button>
      </form>
      {!user && (
        <p className="small muted center">
          Have an account? <Link to={`/login?next=/join/${token}`}>Sign in to join</Link>
        </p>
      )}
    </div>
  )
}
