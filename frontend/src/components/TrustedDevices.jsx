import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { assertPasskey, createPasskey, describeWebAuthnError, passkeysSupported } from '../webauthn.js'

// Path A of the trust model: a passkey on the member's own device. A verification request is only
// "cryptographically confirmed" when that device signs a challenge bound to the request.
export function TrustedDevicesCard({ onChange }) {
  const [creds, setCreds] = useState(null)
  const [nickname, setNickname] = useState('')
  const [password, setPassword] = useState('')
  const [msg, setMsg] = useState(null)
  const [busy, setBusy] = useState(false)
  const load = () => api.get('/webauthn/credentials').then(setCreds).catch(() => setCreds([]))
  useEffect(() => { load() }, [])

  async function add(e) {
    e.preventDefault()
    setBusy(true)
    setMsg(null)
    try {
      const { ceremony_id, options } = await api.post('/webauthn/register/options')
      const credential = await createPasskey(options)
      await api.post('/webauthn/register/verify', { ceremony_id, credential, nickname: nickname.trim() || 'This device', password })
      setNickname('')
      setPassword('')
      setMsg('Added. Family members can now ask you to confirm on this device.')
      await load()
      onChange?.()
    } catch (err) {
      setMsg(err.status ? err.message : describeWebAuthnError(err))
    } finally {
      setBusy(false)
    }
  }

  async function remove(c) {
    const pw = prompt(`Remove "${c.nickname}"? Enter your password to confirm.`)
    if (pw === null) return
    try {
      await api.request('DELETE', `/webauthn/credentials/${c.id}`, { password: pw })
      await load()
      onChange?.()
    } catch (err) {
      setMsg(err.message)
    }
  }

  const supported = passkeysSupported()
  return (
    <div className="card" data-testid="trusted-devices">
      <h3>Trusted devices {creds?.length ? <span className="pill ok">{creds.length}</span> : <span className="pill warn">None</span>}</h3>
      <p className="muted small">
        A passkey on your phone lets your family ask <em>your device</em> to confirm it's you, no voice involved. A voice
        clone cannot answer this. It proves the device answered, not who is holding it, so keep your phone locked.
      </p>
      {creds?.length > 0 && (
        <ul className="members">
          {creds.map((c) => (
            <li key={c.id}>
              <span className="avatar">🔑</span>
              <span className="grow">{c.nickname} <span className="small muted">· added {new Date(c.created_at).toLocaleDateString()}{c.last_used_at ? `, last used ${new Date(c.last_used_at).toLocaleDateString()}` : ''}{c.backup_eligible ? ', synced passkey' : ''}</span></span>
              <button className="link danger small" onClick={() => remove(c)}>Remove</button>
            </li>
          ))}
        </ul>
      )}
      {supported ? (
        <form onSubmit={add} className="row wrap">
          <input placeholder="Device name (e.g. Mom's phone)" value={nickname} onChange={(e) => setNickname(e.target.value)} maxLength={80} />
          <input type="password" placeholder="Your password" value={password} onChange={(e) => setPassword(e.target.value)} required autoComplete="current-password" />
          <button className="primary" disabled={busy}>{busy ? 'Waiting for device…' : '+ Add this device'}</button>
        </form>
      ) : (
        <p className="small error">This browser does not support passkeys.</p>
      )}
      {msg && <p className="small">{msg}</p>}
    </div>
  )
}

// Requests from family members asking this user to prove it's them.
export function VerificationInbox() {
  const [items, setItems] = useState([])
  const [msg, setMsg] = useState({})
  const [done, setDone] = useState([])  // answered requests stay visible until dismissed
  const [intent, setIntent] = useState({})
  const [busy, setBusy] = useState({})
  const load = () => api.get('/verification-requests/inbox').then(setItems).catch(() => {})
  useEffect(() => {
    load()
    const t = setInterval(load, 4000)
    return () => clearInterval(t)
  }, [])

  async function approve(vr) {
    if (!intent[vr.id] || busy[vr.id]) return
    setBusy((b) => ({ ...b, [vr.id]: true }))
    setMsg((m) => ({ ...m, [vr.id]: 'Waiting for your device…' }))
    try {
      const { ceremony_id, options } = await api.post(`/verification-requests/${vr.id}/respond/options`)
      const credential = await assertPasskey(options)
      await api.post(`/verification-requests/${vr.id}/respond/verify`, { ceremony_id, credential })
      setDone((d) => [...d, { id: vr.id, text: `Your verified passkey confirmed this request for ${vr.requester}. This does not prove who is speaking on a phone call.`, ok: true }])
    } catch (err) {
      const text = err.status ? err.message : describeWebAuthnError(err)
      if (err.status && err.status !== 429) setDone((d) => [...d, { id: vr.id, text: `Not confirmed: ${text}`, ok: false }])
      else setMsg({ ...msg, [vr.id]: text })
    }
    setBusy((b) => ({ ...b, [vr.id]: false }))
    load()
  }

  async function deny(vr) {
    if (busy[vr.id]) return
    setBusy((b) => ({ ...b, [vr.id]: true }))
    try {
      await api.post(`/verification-requests/${vr.id}/reject`)
      setDone((d) => [...d, { id: vr.id, text: 'Denied from your signed-in account. The requester will see that this call was not verified.', ok: false }])
    } catch (err) {
      setMsg((m) => ({ ...m, [vr.id]: err.message }))
    } finally {
      setBusy((b) => ({ ...b, [vr.id]: false }))
      load()
    }
  }

  const contextLabel = {
    phone_call: 'a phone call',
    urgent_request: 'an urgent request',
    money_request: 'a money or gift-card request',
    sensitive_info: 'a request for private information',
  }

  if (!items.length && !done.length) return null
  return (
    <div className="card callout" data-testid="verification-inbox">
      <h3>Someone is checking it's you</h3>
      {done.map((d) => (
        <p key={d.id} className={`small ${d.ok ? 'ok-text' : 'error'}`} data-done={d.ok ? 'confirmed' : 'rejected'}>
          {d.text} <button className="link small" onClick={() => setDone((x) => x.filter((y) => y.id !== d.id))}>dismiss</button>
        </p>
      ))}
      {items.map((vr) => (
        <div key={vr.id} className="pending-row">
          <div>
            <strong>{vr.requester}</strong> is asking whether you are personally involved in {contextLabel[vr.interaction_context] || 'a call'}.
            <span className="small muted"> Expires {new Date(vr.expires_at).toLocaleTimeString()}.</span>
            <p className="small muted">Only confirm if you are actually in this interaction with {vr.requester}. Do not approve because someone on another call or message told you to. If unsure, deny and call them on a number you already know.</p>
            <label className="small">
              <input type="checkbox" checked={!!intent[vr.id]} onChange={(e) => setIntent((s) => ({ ...s, [vr.id]: e.target.checked }))} />
              I am personally in this interaction with {vr.requester}.
            </label>
          </div>
          <div className="row">
            <button className="primary" disabled={!intent[vr.id] || busy[vr.id]} onClick={() => approve(vr)}>Yes, it's me · use passkey</button>
            <button disabled={busy[vr.id]} onClick={() => deny(vr)}>No, not me</button>
          </div>
          {msg[vr.id] && <p className="small">{msg[vr.id]}</p>}
        </div>
      ))}
    </div>
  )
}
