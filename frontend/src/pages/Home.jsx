import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../App.jsx'
import { TrustedDevicesCard, VerificationInbox } from '../components/TrustedDevices.jsx'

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
  if (family.my_status !== 'active') return <Waiting family={family} status={family.my_status} onRefresh={() => { refresh(); load() }} />

  const me = family.members.find((m) => m.id === user.id)
  return (
    <div className="stack gap-lg">
      <VerificationInbox />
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
        {family.pending.length > 0 && family.is_owner && <PendingList pending={family.pending} onChange={load} />}
        {family.pending.length > 0 && !family.is_owner && (
          <p className="small muted">{family.pending.length} request{family.pending.length > 1 ? 's' : ''} waiting for the owner's approval.</p>
        )}
        <ul className="members">
          {family.members.map((m) => (
            <li key={m.id}>
              <span className="avatar">{m.display_name[0]?.toUpperCase()}</span>
              <span className="grow">
                {m.display_name} {m.id === user.id && <span className="muted">(you)</span>}
                {m.is_owner && <span className="tag">owner</span>}
              </span>
              {m.has_passkey && <span className="pill ok" title="Has a trusted device">Device 🔑</span>}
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

      <TrustedDevicesCard onChange={load} />
      <PinCard family={family} onChange={load} />

      {me.enrolled && (
        <p className="small muted center">
          <Link to="/enroll">Re-record my voiceprint</Link>
        </p>
      )}
    </div>
  )
}

function Waiting({ family, status, onRefresh }) {
  return (
    <div className="card narrow center">
      <div className="big-emoji">{status === 'pending' ? '⏳' : '🚫'}</div>
      <h2>{status === 'pending' ? `Waiting for ${family.name}'s owner` : 'Not a member'}</h2>
      <p className="muted">
        {status === 'pending'
          ? "The family owner has to confirm who you are before you can record a voiceprint or check calls. Ask them to open Kinvox and approve you."
          : 'Your request to join was declined.'}
      </p>
      {status === 'pending' && <button className="primary" onClick={onRefresh}>Check again</button>}
    </div>
  )
}

// The owner confirms who each applicant is by typing their name. A leaked link only gets someone this far.
function PendingList({ pending, onChange }) {
  const [typed, setTyped] = useState({})
  const [msg, setMsg] = useState({})
  async function approve(p, override = false) {
    try {
      await api.post(`/families/me/members/${p.id}/approve`, { confirm_name: typed[p.id] || '', accept_name_mismatch: override })
      onChange()
    } catch (e) {
      if (e.status === 409 && !override && confirm(`${e.message}\n\nApprove anyway?`)) return approve(p, true)
      setMsg({ ...msg, [p.id]: e.message })
    }
  }
  async function reject(p) {
    if (!confirm(`Decline ${p.display_name}? They will be removed from the family.`)) return
    await api.post(`/families/me/members/${p.id}/reject`)
    onChange()
  }
  return (
    <div className="pending">
      <h3>Waiting for your approval</h3>
      <p className="small muted">Only approve people you know. Check with them in person or on a number you trust if you are not sure who this is.</p>
      {pending.map((p) => (
        <div key={p.id} className="pending-row">
          <div>
            <strong>{p.display_name}</strong>
            <span className="small muted"> · joined {new Date(p.joined_at).toLocaleDateString()} via {p.invited_by}'s link
              {p.invite_intended_name ? ` meant for ${p.invite_intended_name}` : ''}</span>
            {p.invite_intended_name && p.invite_intended_name.toLowerCase() !== p.display_name.toLowerCase() && (
              <span className="pill warn">name differs from invite</span>
            )}
          </div>
          <div className="row">
            <input placeholder={`Type "${p.display_name}" to confirm`} value={typed[p.id] || ''}
              onChange={(e) => setTyped({ ...typed, [p.id]: e.target.value })} />
            <button className="primary" onClick={() => approve(p)}>Approve</button>
            <button className="link danger" onClick={() => reject(p)}>Decline</button>
          </div>
          {msg[p.id] && <p className="error small">{msg[p.id]}</p>}
        </div>
      ))}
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
              by {i.created_by}{i.intended_name ? ` for ${i.intended_name}` : ''}, used {i.uses}{i.max_uses ? `/${i.max_uses}` : '×'}, expires {new Date(i.expires_at).toLocaleDateString()}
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
  const [who, setWho] = useState('')

  async function invite() {
    setStatus(null)
    try {
      const inv = await api.post('/invites', who.trim() ? { intended_name: who.trim() } : {})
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
      <div className="row">
        <input placeholder="Who is this for? (optional)" value={who} onChange={(e) => setWho(e.target.value)} maxLength={80} />
        <button className="primary" onClick={invite}>+ Invite</button>
      </div>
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
      setMsg('Saved. Tell your family in person, never by text or email. Anyone who had the old one is locked out.')
      onChange()
    } catch (err) {
      setMsg(err.message)
    }
  }
  return (
    <div className="card">
      <h3>Family PIN {family.has_pin ? <span className="pill ok">Set</span> : <span className="pill warn">Not set</span>}</h3>
      <p className="muted small">
        A shared secret, separate from the voice check. It still works against a perfect AI clone, so use it whenever
        a call involves money or secrecy. If a "family member" can't give it, hang up and call them back on their
        known number. Use 6–8 digits, or a short phrase like "purple kettle friday" (easier to remember, harder to guess).
      </p>
      {family.is_owner ? (
        <form onSubmit={save} className="row">
          <input placeholder="6-8 digits or a few words" value={pin} onChange={(e) => setPin(e.target.value)} maxLength={48} required />
          <button>{family.has_pin ? 'Change PIN' : 'Set PIN'}</button>
        </form>
      ) : (
        !family.has_pin && <p className="small">Ask the family owner to set one.</p>
      )}
      {msg && <p className="small">{msg}</p>}
    </div>
  )
}
