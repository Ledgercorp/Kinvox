// Browser side of the passkey flows. The server (py_webauthn) builds and verifies everything;
// this file only converts between the JSON the API speaks and the ArrayBuffers WebAuthn wants.

const b64ToBuf = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(s.length / 4) * 4, '=')), (c) => c.charCodeAt(0))
const bufToB64 = (b) => btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')

export const passkeysSupported = () => typeof window !== 'undefined' && !!window.PublicKeyCredential && !!navigator.credentials

function withBuffers(options) {
  const o = { ...options, challenge: b64ToBuf(options.challenge) }
  if (o.user) o.user = { ...o.user, id: b64ToBuf(o.user.id) }
  for (const k of ['excludeCredentials', 'allowCredentials'])
    if (o[k]) o[k] = o[k].map((c) => ({ ...c, id: b64ToBuf(c.id) }))
  return o
}

function toJSON(cred) {
  const r = cred.response
  const out = {
    id: cred.id, rawId: bufToB64(cred.rawId), type: cred.type,
    authenticatorAttachment: cred.authenticatorAttachment ?? null,
    clientExtensionResults: cred.getClientExtensionResults ? cred.getClientExtensionResults() : {},
    response: { clientDataJSON: bufToB64(r.clientDataJSON) },
  }
  if (r.attestationObject) {
    out.response.attestationObject = bufToB64(r.attestationObject)
    out.response.transports = r.getTransports ? r.getTransports() : []
  } else {
    out.response.authenticatorData = bufToB64(r.authenticatorData)
    out.response.signature = bufToB64(r.signature)
    out.response.userHandle = r.userHandle ? bufToB64(r.userHandle) : null
  }
  return out
}

export async function createPasskey(optionsJSON) {
  const cred = await navigator.credentials.create({ publicKey: withBuffers(optionsJSON) })
  if (!cred) throw new Error('No passkey was created.')
  return toJSON(cred)
}

export async function assertPasskey(optionsJSON) {
  const cred = await navigator.credentials.get({ publicKey: withBuffers(optionsJSON) })
  if (!cred) throw new Error('No passkey was used.')
  return toJSON(cred)
}

export function describeWebAuthnError(e) {
  if (e?.name === 'NotAllowedError') return 'The passkey prompt was cancelled or timed out.'
  if (e?.name === 'InvalidStateError') return 'This device already has a passkey for this account.'
  if (e?.name === 'SecurityError') return 'Passkeys only work on the address Kinvox is configured for.'
  return e?.message || 'Passkey failed.'
}
