// Plain-language result of a voice check. The raw evidence is available under
// "Technical details" but is never the headline.

// One primary explanation for "could not verify", most important first. Full reasons are in the details.
const HINTS = [
  ['spoof_check_unavailable', () => 'Our AI-voice check is unavailable right now.'],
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
  const hints = result.outcome === 'could_not_verify' ? explain(result.reasons, name) : []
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
  const sp = d.speaker
  const sf = d.spoof
  const q = d.audio_quality
  return (
    <details className="tech">
      <summary>Technical details</summary>
      <table>
        <tbody>
          <tr><th>Decision</th><td>{d.decision} (confidence: {d.authentication_confidence})</td></tr>
          <tr><th>Reasons</th><td>{d.decision_reasons.join(', ')}</td></tr>
          <tr><th>Speaker similarity</th><td>{fmt(sp.similarity, 3)} (match ≥ {fmt(sp.accept_threshold, 3)}, mismatch &lt; {fmt(sp.reject_threshold, 3)}; {sp.comparison || 'not compared'})</td></tr>
          <tr><th>Synthetic-speech score</th><td>{sf.available ? `${fmt(sf.probability, 4)} (clear < ${fmt(sf.clear_threshold, 4)}, flag ≥ ${fmt(sf.flag_threshold, 4)}; ${sf.windows} window${sf.windows === 1 ? '' : 's'}${sf.flag_reliable_on_channel === false ? '; not trusted on this channel' : ''}${sf.clone_resistance_validated === false ? '; clone resistance not validated' : ''})` : `unavailable${sf.detail ? `: ${sf.detail}` : ''}`}</td></tr>
          <tr><th>Channel</th><td>{d.channel_classification}</td></tr>
          <tr><th>Audio</th><td>{fmt(q.speech_s, 1)}s speech, SNR ≈ {fmt(q.snr_db, 0)} dB, quality {q.level}{q.issues.length ? ` (${q.issues.join(', ')})` : ''}</td></tr>
          <tr><th>Replay</th><td>not assessed</td></tr>
          <tr><th>Models</th><td>{d.models.speaker}; {d.models.antispoof}; {d.models.engine}</td></tr>
          <tr><th>Calibration</th><td>{d.calibration.version} ({d.calibration.status})</td></tr>
          <tr><th>Check ID</th><td>{result.check_id}</td></tr>
        </tbody>
      </table>
    </details>
  )
}
