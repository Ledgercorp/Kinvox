import { useState } from 'react'
import { Link, Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../App.jsx'
import { assertPasskey, describeWebAuthnError, passkeysSupported } from '../webauthn.js'

export default function AuthPage({ mode }) {
  const isSignup = mode === 'signup'
  const { user, signIn } = useAuth()
  const nav = useNavigate()
  const rawNext = useSearchParams()[0].get('next')
  const next = rawNext && rawNext.startsWith('/') && !rawNext.startsWith('//') ? rawNext : null
  const [form, setForm] = useState({ display_name: '', email: '', password: '', family_name: '' })
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })

  async function submit(e) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const body = isSignup ? form : { email: form.email, password: form.password }
      const auth = await api.post(isSignup ? '/auth/signup' : '/auth/login', body)
      signIn(auth)
      nav(next || (isSignup ? '/enroll' : '/'))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function passkeyLogin() {
    setError(null)
    if (!form.email) return setError('Enter your email, then use your passkey.')
    setBusy(true)
    try {
      const { ceremony_id, options } = await api.post('/webauthn/login/options', { email: form.email })
      const credential = await assertPasskey(options)
      const auth = await api.post('/webauthn/login/verify', { email: form.email, ceremony_id, credential })
      signIn(auth)
      nav(next || '/')
    } catch (err) {
      setError(err.status ? err.message : describeWebAuthnError(err))
    } finally {
      setBusy(false)
    }
  }

  if (user) return <Navigate to={next || '/'} replace />

  return (
    <div className="card narrow">
      {isSignup && (
        <div className="hero">
          <h1>Know it's really them.</h1>
          <p className="muted">
            AI can clone a voice from a few seconds of audio. Kinvox lets your family check a caller's
            voice against their real voiceprint, with a family PIN as backup.
          </p>
        </div>
      )}
      <h2>{isSignup ? 'Start your family' : 'Sign in'}</h2>
      <form onSubmit={submit} className="stack">
        {isSignup && (
          <>
            <label>Your name<input value={form.display_name} onChange={set('display_name')} required autoComplete="given-name" /></label>
            <label>Family name<input value={form.family_name} onChange={set('family_name')} placeholder="e.g. The Riveras" required /></label>
          </>
        )}
        <label>Email<input type="email" value={form.email} onChange={set('email')} required autoComplete="email" /></label>
        <label>
          Password
          <input type="password" value={form.password} onChange={set('password')} required minLength={isSignup ? 8 : undefined}
            autoComplete={isSignup ? 'new-password' : 'current-password'} />
        </label>
        {error && <p className="error">{error}</p>}
        <button className="primary" disabled={busy}>{busy ? 'One moment…' : isSignup ? 'Create family' : 'Sign in'}</button>
      </form>
      {!isSignup && passkeysSupported() && (
        <p className="center"><button type="button" className="link" onClick={passkeyLogin} disabled={busy}>🔑 Sign in with a passkey instead</button></p>
      )}
      <p className="small muted center">
        {isSignup ? <>Already have an account? <Link to="/login">Sign in</Link></> : <>New here? <Link to="/signup">Create a family</Link></>}
      </p>
      {isSignup && <p className="small muted center">Invited by family? Open the link they sent you.</p>}
    </div>
  )
}
