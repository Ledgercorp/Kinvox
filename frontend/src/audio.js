// Browser-side audio helpers. Everything sent to the API is 16 kHz mono 16-bit WAV,
// so the server never needs ffmpeg and uploads stay small (~32 KB/s).

export const TARGET_SR = 16000

export async function startRecording(onLevel) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
  })
  const ctx = new (window.AudioContext || window.webkitAudioContext)()
  const source = ctx.createMediaStreamSource(stream)
  // ScriptProcessor is deprecated but universally supported and fine for short clips.
  const proc = ctx.createScriptProcessor(4096, 1, 1)
  const chunks = []
  proc.onaudioprocess = (e) => {
    const data = e.inputBuffer.getChannelData(0)
    chunks.push(new Float32Array(data))
    if (onLevel) {
      let peak = 0
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]))
      onLevel(peak)
    }
  }
  source.connect(proc)
  proc.connect(ctx.destination)

  return {
    async stop() {
      proc.disconnect()
      source.disconnect()
      stream.getTracks().forEach((t) => t.stop())
      const sr = ctx.sampleRate
      await ctx.close()
      const samples = concat(chunks)
      return encodeWav(await resample(samples, sr, TARGET_SR), TARGET_SR)
    },
  }
}

// Decode any format the browser understands (m4a, mp3, webm, ogg, wav...) to 16 kHz WAV.
export async function fileToWav(file) {
  const buf = await file.arrayBuffer()
  const ctx = new (window.AudioContext || window.webkitAudioContext)()
  try {
    const audio = await ctx.decodeAudioData(buf)
    const mono = new Float32Array(audio.length)
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const ch = audio.getChannelData(c)
      for (let i = 0; i < ch.length; i++) mono[i] += ch[i] / audio.numberOfChannels
    }
    return encodeWav(await resample(mono, audio.sampleRate, TARGET_SR), TARGET_SR)
  } finally {
    ctx.close()
  }
}

export const wavDuration = (blob) => (blob.size - 44) / 2 / TARGET_SR

function concat(chunks) {
  const out = new Float32Array(chunks.reduce((n, c) => n + c.length, 0))
  let off = 0
  for (const c of chunks) {
    out.set(c, off)
    off += c.length
  }
  return out
}

async function resample(samples, fromSr, toSr) {
  if (fromSr === toSr || samples.length === 0) return samples
  const length = Math.ceil((samples.length * toSr) / fromSr)
  const off = new OfflineAudioContext(1, length, toSr)
  const buf = off.createBuffer(1, samples.length, fromSr)
  buf.copyToChannel(samples, 0)
  const src = off.createBufferSource()
  src.buffer = buf
  src.connect(off.destination)
  src.start()
  return (await off.startRendering()).getChannelData(0)
}

function encodeWav(samples, sr) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2))
  const str = (o, s) => [...s].forEach((ch, i) => view.setUint8(o + i, ch.charCodeAt(0)))
  str(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  str(8, 'WAVE')
  str(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, sr, true)
  view.setUint32(28, sr * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  str(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([view], { type: 'audio/wav' })
}
