// Plain-language result of a voice check. The raw evidence is available under
// "Technical details" but is never the headline.

// One primary explanation for "could not verify", most important first. Full reasons are in the details.
const HINTS = [
  ['spoof_check_unavailable', () => 'Our AI-voice check is unavailable right now.'],
  ['replay_suspected', (n) => `This may be a recording of ${n} being played back, not ${n} speaking live.`],
  ['challenge_failed', () => "The caller didn't say the phrase you asked for."],
  ['challenge_asr_failed', () => "We couldn't make out the words clearly enough to check the phrase."],
  ['challenge_expired', () => 'The phrase expired. Ask for a new one and record again.'],
  ['challenge_already_used', () => 'That phrase was already used. Ask for a new one.'],
  ['voiceprint_missing_for_channel', (n) => `${n} needs to re-record their voiceprint before phone-quality clips can be checked.`],
  ['voiceprint_model_outdated', (n) => `${n} needs to re-record their voiceprint (our voice model was updated).`],
  ['voice_does_not_appear_to_match', (n) => `The voice doesn't seem to match ${n}, but the recording is too noisy to be sure.`],
  ['clone_detection_unvalidated', (n, r) =>
    r.includes('voice_resembles_claimed_person')
      ? `The voice sounds like ${n}, but Kinvox can't yet tell a good AI copy of a voice from the real person.`
      : "Kinvox can't yet tell a good AI copy of a voice from the real person."],
  ['spoof_score_inconclusive', () => "We couldn't rule out an AI-generated voice."],
  ['speaker_similarity_inconclusive', (n) => `The voice is somewhat like ${n}, but not close enough to confirm.`],
  ['spoof_check_unreliable_on_channel', () => "Our AI-voice check isn't reliable on this kind of recording."],
  ['channel_uncalibrated', () => "We can't judge this kind of recording reliably yet."],
  ['speaker_similarity_unavailable', () => "We couldn't compare this recording to the voiceprint."],
]

function explain(reasons, name) {
  const primary = HINTS.find(([code]) => reasons.includes(code))
  const lines = primary ? [primary[1](name, reasons)] : []
  if (reasons.includes('audio_quality_degraded') && primary?.[0] !== 'voice_does_not_appear_to_match')
    lines.push('The recording was also noisy or distorted.')
  return lines
}

const OUTCOMES = {
  likely_authentic: {
    tone: 'verified',
    icon: '✅',
    title: (n) => `Likely ${n}`,
    body: (n) =>
      `The voice matches ${n} and we found no signs of an AI-generated voice. We can't rule out a recording of their real voice being played back, so if they ask for money or secrecy, still check the family PIN.`,
  },
  could_not_verify: {
    tone: 'unsure',
    icon: '❔',
    title: () => 'Could not verify',
    body: (n) => `We couldn't confirm this is ${n}. Hang up and call them back on the number you know, or ask for the family PIN.`,
  },
  possible_ai_voice: {
    tone: 'flagged',
    icon: '🤖',
    title: () => 'Possible AI-generated voice',
    body: (n, reasons) =>
      `${reasons.includes('voice_resembles_claimed_person') ? `This sounds like ${n}, but it` : 'This'} may be a computer-generated voice. Don't send money or share information. Hang up and call ${n} on the number you know.`,
  },
  no_match: {
    tone: 'flagged',
    icon: '⚠️',
    title: (n) => `Voice does not match ${n}`,
    body: () => 'Treat this call as a possible scam. Hang up and call them back on the number you know, or ask for the family PIN.',
  },
  poor_audio: {
    tone: 'unsure',
    icon: '🎙️',
    title: () => 'Recording quality too poor',
    body: () => "We couldn't hear enough clear speech to check. Record again with the speaker on loudspeaker, close to your phone, for at least 5 seconds.",
  },
}

export default function Result({ result }) {
  const o = OUTCOMES[result.outcome] ?? OUTCOMES.could_not_verify
  const name = result.claimed_display_name
  const hints = result.outcome === 'could_not_verify'
    ? explain([...(result.details?.blocking_reasons || []), ...result.reasons], name)
    : []
  return (
    <div className={`card result ${o.tone}`}>
      <div className="result-head">
        <span className="big-emoji">{o.icon}</span>
        <div>
          <h2>{o.title(name)}</h2>
          {hints.map((h) => <p key={h} className="small">{h}</p>)}
          <p>{o.body(name, result.reasons)}</p>
        </div>
      </div>
      <TechnicalDetails result={result} />
    </div>
  )
}

const fmt = (x, d = 2) => (x === null || x === undefined ? '–' : Number(x).toFixed(d))

function TechnicalDetails({ result }) {
  const d = result.details
  const q = d.audio_quality
  const spoofRows = d.spoof_detector_results || []
  const cons = d.spoof_consensus || {}
  return (
    <details className="tech">
      <summary>Technical details</summary>
      <table>
        <tbody>
          <tr><th>Decision</th><td>{d.decision} (confidence: {d.authentication_confidence})</td></tr>
          <tr><th>Blocking</th><td>{(d.blocking_reasons || []).join(', ') || '–'}</td></tr>
          <tr><th>Reasons</th><td>{d.decision_reasons.join(', ')}</td></tr>
          <tr><th>Speaker similarity</th><td>{fmt(d.speaker_similarity, 3)} (match ≥ {fmt(d.speaker_threshold?.accept, 3)}, mismatch &lt; {fmt(d.speaker_threshold?.reject, 3)}; {d.speaker?.detail?.comparison || 'not compared'})</td></tr>
          {spoofRows.map((r) => (
            <tr key={r.model_name}><th>AI-voice: {r.model_name.split('@')[0]}</th><td>
              {r.status === 'ok'
                ? `${fmt(r.score, 4)} (clear < ${fmt(r.threshold?.clear, 4)}, flag ≥ ${fmt(r.threshold?.flag, 4)}; ${r.detail?.windows ?? '?'} window${r.detail?.windows === 1 ? '' : 's'})`
                : `${r.status}${r.failure_reason ? `: ${r.failure_reason}` : ''}`}
            </td></tr>
          ))}
          <tr><th>AI-voice consensus</th><td>{cons.status}{cons.flagged_by?.length ? ` (flagged by ${cons.flagged_by.map((n) => n.split('@')[0]).join(', ')})` : ''}{cons.clone_resistance_validated === false ? '; clone resistance not validated' : ''}</td></tr>
          <tr><th>Replay</th><td>{d.replay_status}{d.replay_score != null ? ` (${fmt(d.replay_score, 3)})` : ''}</td></tr>
          <tr><th>Challenge</th><td>{d.challenge_status}{d.challenge_match != null ? ` (match ${fmt(d.challenge_match, 2)})` : ''}{d.challenge?.detail?.recognized_text ? `; heard: "${d.challenge.detail.recognized_text}"` : ''}</td></tr>
          {d.challenge_session && <tr><th>Strong check</th><td>step {d.challenge_session.step + 1} ({d.challenge_session.step_kind}): {d.challenge_session.step_status}; session {d.challenge_session.status}, {d.challenge_session.steps_passed}/{d.challenge_session.steps_total} passed</td></tr>}
          <tr><th>Channel</th><td>{d.channel_classification}{d.channel_profile && d.channel_profile !== d.channel_classification ? ` (profile ${d.channel_profile})` : ''}</td></tr>
          <tr><th>Audio</th><td>{fmt(q.speech_s, 1)}s speech, SNR ≈ {fmt(q.snr_db, 0)} dB, quality {q.level}{q.issues.length ? ` (${q.issues.join(', ')})` : ''}</td></tr>
          <tr><th>Models</th><td>{d.model_versions?.speaker}; {(d.model_versions?.spoof || []).join(', ')}; replay {d.model_versions?.replay}; asr {d.model_versions?.asr || '–'}; {d.engine}</td></tr>
          <tr><th>Calibration</th><td>{d.calibration.version} ({d.calibration.status}{d.calibration.frozen ? ', frozen' : ''})</td></tr>
          <tr><th>Check ID</th><td>{result.check_id}</td></tr>
        </tbody>
      </table>
    </details>
  )
}
