import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../App.jsx'

export default function Home() {
  const { user, refresh } = useAuth()
  const [family, setFamily] = useState(null)
  const [error, setError] = useState(null)

  const load = () => api.get('/families/me').then(setFamily).catch((e) => setError(e.message))
  useEffect(() => {
    if (user.family_id) load()
  }, [user.family_id])

  if (!user.family_id) return <CreateFamily onCreated={refresh} />
  if (error) return <p className="error">{error}</p>
  if (!family) return <p className="muted">Loading…</p>

  const me = family.members.find((m) => m.id === user.id)
  return (
    <div className="stack gap-lg">
      {!me.enrolled && (
        <div className="card callout">
          <h3>Step 1: Record your voiceprint</h3>
          <p className="muted">Takes 15 seconds. Your family can then check that calls from you are really you.</p>
          <Link to="/enroll" className="button primary">Record my voice</Link>
        </div>
      )}

      <div className="card">
        <div className="row between">
          <h2>{family.name}</h2>
          <InviteButton familyName={family.name} />
        </div>
        <ul className="members">
          {family.members.map((m) => (
            <li key={m.id}>
              <span className="avatar">{m.display_name[0]?.toUpperCase()}</span>
              <span className="grow">
                {m.display_name} {m.id === user.id && <span className="muted">(you)</span>}
                {m.is_owner && <span className="tag">owner</span>}
              </span>
              {m.enrolled ? <span className="pill ok">Voiceprint ✓</span> : <span className="pill warn">Not enrolled</span>}
              {family.is_owner && m.id !== user.id && <RemoveMember member={m} onRemoved={load} />}
            </li>
          ))}
        </ul>
        {family.members.length === 1 && (
          <p className="small muted">Invite the people you'd want to check a call from: parents, grandparents, kids.</p>
        )}
        <ActiveInvites isOwner={family.is_owner} me={user.display_name} />
      </div>

      <div className="card">
        <h3>Got a suspicious call?</h3>
        <p className="muted">Record or upload what the caller said and we'll compare it to their voiceprint.</p>
        <Link to="/verify" className="button primary">Check a call</Link>
      </div>

      <PinCard family={family} onChange={load} />

      {me.enrolled && (
        <p className="small muted center">
          <Link to="/enroll">Re-record my voiceprint</Link>
        </p>
      )}
    </div>
  )
}

function CreateFamily({ onCreated }) {
  const [name, setName] = useState('')
  const [error, setError] = useState(null)
  async function submit(e) {
    e.preventDefault()
    try {
      await api.post('/families', { name })
      await onCreated()
    } catch (err) {
      setError(err.message)
    }
  }
  return (
    <div className="card narrow">
      <h2>Create your family</h2>
      <p className="muted">Or open an invite link from a family member to join theirs.</p>
      <form onSubmit={submit} className="stack">
        <label>Family name<input value={name} onChange={(e) => setName(e.target.value)} required /></label>
        {error && <p className="error">{error}</p>}
        <button className="primary">Create family</button>
      </form>
    </div>
  )
}

function RemoveMember({ member, onRemoved }) {
  async function remove() {
    if (!confirm(`Remove ${member.display_name} from the family? Their voiceprint will be deleted.`)) return
    await api.del(`/families/me/members/${member.id}`)
    onRemoved()
  }
  return <button className="link danger small" onClick={remove} title="Remove from family">Remove</button>
}

// Anyone holding a live link can join and enrol a voice under any name, so links should be revocable.
function ActiveInvites({ isOwner, me }) {
  const [invites, setInvites] = useState([])
  const load = () => api.get('/invites').then(setInvites).catch(() => {})
  useEffect(() => {
    load()
    const onNew = () => load()
    window.addEventListener('kinvox:invite-created', onNew)
    return () => window.removeEventListener('kinvox:invite-created', onNew)
  }, [])
  if (!invites.length) return null
  return (
    <div className="invites">
      <p className="small muted">Active invite links (anyone with a link can join until it expires or is revoked):</p>
      <ul>
        {invites.map((i) => (
          <li key={i.token} className="small">
            <span className="grow">
              by {i.created_by}, used {i.uses}×, expires {new Date(i.expires_at).toLocaleDateString()}
            </span>
            {(isOwner || i.created_by === me) && (
              <button className="link danger small" onClick={() => api.del(`/invites/${i.token}`).then(load)}>Revoke</button>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

function InviteButton({ familyName }) {
  const [status, setStatus] = useState(null)
  const [link, setLink] = useState(null)

  async function invite() {
    setStatus(null)
    try {
      const inv = await api.post('/invites')
      setLink(inv.url)
      window.dispatchEvent(new Event('kinvox:invite-created'))
      const text = `Join ${familyName} on Kinvox so we can tell real calls from AI voice clones:`
      if (navigator.share) {
        await navigator.share({ title: 'Join our family on Kinvox', text, url: inv.url }).catch(() => {})
      } else {
        await navigator.clipboard?.writeText(inv.url)
        setStatus('Link copied. Paste it in your family chat.')
      }
    } catch (e) {
      setStatus(e.message)
    }
  }

  return (
    <div className="invite">
      <button className="primary" onClick={invite}>+ Invite family</button>
      {link && (
        <div className="invite-link">
          <input readOnly value={link} onFocus={(e) => e.target.select()} />
          {status && <span className="small muted">{status}</span>}
        </div>
      )}
    </div>
  )
}

function PinCard({ family, onChange }) {
  const [pin, setPin] = useState('')
  const [msg, setMsg] = useState(null)
  async function save(e) {
    e.preventDefault()
    try {
      await api.put('/families/me/pin', { pin })
      setPin('')
      setMsg('PIN saved. Tell your family in person, never by text or email.')
      onChange()
    } catch (err) {
      setMsg(err.message)
    }
  }
  return (
    <div className="card">
      <h3>Family PIN {family.has_pin ? <span className="pill ok">Set</span> : <span className="pill warn">Not set</span>}</h3>
      <p className="muted small">
        A shared secret number, separate from the voice check. It still works against a perfect AI clone, so use
        it whenever a call involves money or secrecy. If a "family member" can't give the PIN, hang up and call them
        back on their known number.
      </p>
      {family.is_owner ? (
        <form onSubmit={save} className="row">
          <input inputMode="numeric" pattern="\d{4,8}" placeholder="4-8 digits" value={pin}
            onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} maxLength={8} required />
          <button>{family.has_pin ? 'Change PIN' : 'Set PIN'}</button>
        </form>
      ) : (
        !family.has_pin && <p className="small">Ask the family owner to set one.</p>
      )}
      {msg && <p className="small">{msg}</p>}
    </div>
  )
}
