// Browser E2E for the Strong Check (challenge protocol v2) against a real local ASR
// (sherpa-onnx Whisper). The "caller" is a text-to-speech voice (Coqui VCTK VITS) reading the
// answers, uploaded as clips: this exercises the UI, the session protocol and the recogniser,
// not the speaker/anti-spoof models (run the API with KINVOX_EMBEDDER=fake for speed).
//
//   TTS_HELPER=/path/say_server.py NODE_PATH=$(npm root -g) node e2e/strong_check.cjs
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const BASE = 'http://localhost:5173';
const SHOTS = process.env.SHOTS || __dirname + '/shots';
const TMP = process.env.TMP_DIR || '/tmp/claude-0/strong';
const ENROLL_WAV = process.env.ENROLL_WAV;  // a >= 10 s speech clip for the fake microphone
const PW = 'password123';
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
fs.mkdirSync(TMP, { recursive: true });
fs.mkdirSync(SHOTS, { recursive: true });

// --- TTS helper process ------------------------------------------------------------------------
const tts = spawn(process.env.TTS_PYTHON || '/home/user/ttsvenv/bin/python', [process.env.TTS_HELPER], { stdio: ['pipe', 'pipe', 'inherit'] });
let ttsBuf = '', ttsWaiters = [];
tts.stdout.on('data', (d) => {
  ttsBuf += d.toString();
  let i;
  while ((i = ttsBuf.indexOf('\n')) >= 0) {
    const line = ttsBuf.slice(0, i); ttsBuf = ttsBuf.slice(i + 1);
    if (ttsWaiters.length && (line.startsWith('done') || line === 'ready')) ttsWaiters.shift()(line);
  }
});
const ttsLine = () => new Promise((r) => ttsWaiters.push(r));
async function say(text, out) { tts.stdin.write(`${text}\t${out}\n`); return ttsLine(); }

// --- what a cooperative caller answers, derived from the prompt ----------------------------------
function answerFor(prompt) {
  const q = prompt.match(/"([^"]+)"/);
  if (prompt.startsWith('Please say these numbers')) return q[1].replace(/,/g, ' ');
  if (prompt.startsWith('Say these two words in reverse')) return q[1].split(' ').reverse().join(' ');
  if (prompt.startsWith('Please say:')) return q[1];
  const m = prompt.match(/what is (\d+) plus (\d+)/);
  if (m) return String(Number(m[1]) + Number(m[2]));
  throw new Error('unknown prompt: ' + prompt);
}

async function browser(file) {
  const args = ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'];
  if (file) args.push(`--use-file-for-fake-audio-capture=${file}`);
  const b = await chromium.launch({ args });
  const ctx = await b.newContext({ viewport: { width: 420, height: 960 }, permissions: ['microphone'] });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => log('PAGEERROR', e.message));
  return { b, page };
}

async function signup(page, { name, email, family, invite }) {
  await page.goto(invite ? invite : BASE + '/signup');
  await page.waitForSelector('input[autocomplete=given-name]');
  await page.fill('input[autocomplete=given-name]', name);
  if (family) await page.fill('input[placeholder*="Riveras"]', family);
  await page.fill('input[type=email]', email);
  await page.fill('input[type=password]', PW);
  await page.click(invite ? 'button:has-text("Join")' : 'button.primary');
  await page.waitForURL((u) => !u.pathname.startsWith('/signup') && !u.pathname.startsWith('/join'));
}

async function runStrongCheck(page, label, sabotageStep = -1) {
  await page.goto(BASE + '/verify');
  await page.selectOption('select', { label: 'Sam' });
  await page.click('[data-testid=check-mode] button:has-text("Strong")');
  await page.click('button:has-text("Start strong check")');
  await page.click('.tabs:not(.small) button:has-text("Upload")');
  const steps = [];
  for (let i = 0; i < 4; i++) {
    await page.waitForSelector('[data-testid=strong-check] p:has-text("Step ' + (i + 1) + ' of 4")');
    const prompt = (await page.textContent('[data-testid=strong-check] p:has-text("Step ' + (i + 1) + ' of 4")')).replace(/^.*?:\s*/, '').replace(/\. Record their answer.*$/, '');
    let answer = answerFor(prompt);
    if (i === sabotageStep) answer = answer.split(' ').reverse().join(' ') + ' maybe';
    const out = path.join(TMP, `${label}_step${i}.wav`);
    const t0 = Date.now();
    const done = await say(answer, out);
    log(`[${label}] step ${i + 1}: "${prompt}" -> caller says "${answer}" (${done.split(' ').pop()}s, tts ${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    await page.setInputFiles('input[type=file]', out);
    await page.waitForSelector('p.small:has-text("s")');
    await page.click('button.primary.big');
    await page.waitForSelector('.result', { timeout: 120000 });
    await page.waitForSelector(`[data-testid=strong-check] li[data-step-status]:nth-child(${i + 1}):not([data-step-status=pending])`, { timeout: 20000 });
    const li = await page.$eval(`[data-testid=strong-check] li:nth-child(${i + 1})`, (el) => ({ status: el.dataset.stepStatus, text: el.textContent }));
    steps.push(li);
    log(`   -> ${li.status}: ${li.text}`);
    const status = await page.getAttribute('[data-testid=strong-check]', 'data-status');
    if (status !== 'open') break;
    await page.click('[data-testid=strong-check] button:has-text("Next step")');
  }
  await page.screenshot({ path: `${SHOTS}/strong_${label}.png`, fullPage: true });
  const status = await page.getAttribute('[data-testid=strong-check] ', 'data-status');
  const summary = (await page.$eval('[data-testid=strong-check]', (el) => el.textContent)).slice(-260);
  return { status, steps, summary };
}

(async () => {
  log('waiting for TTS…'); await ttsLine(); log('TTS ready');
  const mom = await browser();
  const sam = await browser(ENROLL_WAV);
  await signup(mom.page, { name: 'Mom', email: 'mom.sc@example.com', family: 'Rivera' });
  await mom.page.goto(BASE + '/');
  await mom.page.fill('input[placeholder*="Who is this for"]', 'Sam');
  await mom.page.click('button:has-text("Invite")');
  const link = await mom.page.inputValue('.invite-link input');
  await signup(sam.page, { name: 'Sam', email: 'sam.sc@example.com', invite: link });
  await mom.page.goto(BASE + '/');
  await mom.page.fill('input[placeholder*="Type"]', 'Sam');
  await mom.page.click('button:has-text("Approve")');
  await mom.page.waitForSelector('li:has-text("Sam")');
  // Sam enrols through the (fake) microphone
  await sam.page.goto(BASE + '/enroll');
  await sam.page.waitForSelector('h2:has-text("voiceprint")');
  await sam.page.check('input[type=checkbox]');
  await sam.page.click('text=Start recording');
  await sam.page.waitForTimeout(13500);
  await sam.page.click('button:has-text("Stop")');
  await sam.page.click('text=Save voiceprint');
  await sam.page.waitForSelector('.card .error, h2:has-text("Voiceprint saved")', { timeout: 90000 });
  log('[sam]', await sam.page.textContent('.card h2'));

  const results = {};
  results.cooperative = await runStrongCheck(mom.page, 'cooperative');
  log('cooperative:', results.cooperative.status);
  results.wrong_reverse = await runStrongCheck(mom.page, 'wrong_reverse', 1);
  log('wrong on step 2:', results.wrong_reverse.status);
  console.log(JSON.stringify(results, null, 1));
  tts.stdin.end();
  await Promise.all([mom.b.close(), sam.b.close()]);
  process.exit(0);
})().catch((e) => { console.error('FAILED', e); process.exit(1); });
