// Phase 3 browser e2e with real models: Resemblyzer + AASIST + AASIST-L + Whisper + Postgres.
// Covers: approval flow, leaked-link applicant blocked, challenge-response with a genuine-speech
// upload (wrong words), a YourTTS clone saying the correct phrase (real-time clone attack), PIN rules.
const { chromium } = require('playwright');
const fs = require('fs');
const { execFileSync } = require('child_process');
const D = (process.env.FIXTURES || __dirname + '/fixtures') + '/', OUT = (process.env.SHOTS || __dirname + '/shots') + '/';
fs.mkdirSync(OUT, { recursive: true });
const BASE = 'http://localhost:5173', API = 'http://localhost:8000/api';
const stamp = Date.now();
const log = (...a) => console.log(...a);

async function api(page, method, path, body, token) {
  return page.evaluate(async ({ method, path, body, token }) => {
    const r = await fetch('/api' + path, { method, headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + token }, body: body ? JSON.stringify(body) : undefined });
    return { status: r.status, body: await r.json().catch(() => null) };
  }, { method, path, body, token });
}
const tokenOf = (page) => page.evaluate(() => localStorage.getItem('kinvox_token'));

async function browser(file) {
  const args = ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'];
  if (file) args.push(`--use-file-for-fake-audio-capture=${file}`);
  const b = await chromium.launch({ args });
  const ctx = await b.newContext({ viewport: { width: 420, height: 900 }, permissions: ['microphone'] });
  const page = await ctx.newPage();
  page.on('pageerror', e => log('PAGEERROR', e.message));
  return { b, page };
}

async function recordEnrollment(page, password) {
  await page.waitForSelector('h2:has-text("voiceprint")');
  await page.check('input[type=checkbox]');
  await page.click('text=Start recording');
  await page.waitForTimeout(13500);
  await page.click('button:has-text("Stop")');
  if (password) await page.fill('input[type=password]', password);
  await page.click('text=Save voiceprint');
  await page.waitForSelector('.card .error, h2:has-text("Voiceprint saved")', { timeout: 90000 });
  return page.textContent('.card h2');
}

async function signupUI(page, name, email, family) {
  await page.goto(BASE + '/signup');
  await page.getByLabel('Your name').fill(name);
  await page.getByLabel('Family name').fill(family);
  await page.fill('input[type=email]', email);
  await page.fill('input[type=password]', 'password123');
  await page.click('button:has-text("Create family")');
}

async function check(page, clip, label, withChallenge) {
  await page.goto(BASE + '/verify');
  await page.selectOption('select', { label: 'Bob' });
  let phrase = null;
  if (withChallenge) {
    await page.click('button:has-text("Get a phrase")');
    await page.waitForSelector('.challenge-phrase');
    phrase = (await page.textContent('.challenge-phrase')).replace(/"/g, '');
    if (typeof clip === 'function') clip = clip(phrase);
  }
  await page.click('text=Upload a clip');
  await page.setInputFiles('input[type=file]', clip);
  await page.click('button:has-text("Does this sound like Bob?")');
  await page.waitForSelector('.result, .card .error', { timeout: 120000 });
  const title = await page.textContent('.result h2').catch(() => null);
  const hint = await page.$$eval('.result p.small', ps => ps.map(p => p.innerText).join(' | ')).catch(() => '');
  await page.click('.tech summary').catch(() => {});
  const rows = await page.$$eval('.tech tr', rows => Object.fromEntries(rows.map(r => [r.children[0].innerText, r.children[1].innerText.replace(/\s+/g, ' ')]))).catch(() => ({}));
  log(`[${label}] phrase=${phrase} => ${title}\n   hint: ${hint}\n   ${['Blocking', 'Speaker similarity', 'AI-voice consensus', 'Challenge', 'Replay'].map(k => `${k}: ${rows[k]}`).join(' | ')}`);
  await page.screenshot({ path: OUT + `verify-${label}.png`, fullPage: true });
}

(async () => {
  // Alice creates the family and enrolls (real speech via fake mic).
  const A = await browser(D + 'alice_mic.wav');
  await signupUI(A.page, 'Alice', `alice${stamp}@example.com`, 'The Riveras');
  log('[alice enroll] =>', await recordEnrollment(A.page));
  await A.page.goto(BASE + '/');
  await A.page.fill('input[placeholder="Who is this for? (optional)"]', 'Bob');
  await A.page.click('button:has-text("+ Invite")');
  const link = await A.page.inputValue('.invite-link input');
  await A.page.fill('input[placeholder="6-8 digits or a few words"]', 'purple kettle friday');
  await A.page.click('button:has-text("Set PIN")');
  await A.page.waitForSelector('text=Saved.');
  log('[PIN set] passphrase accepted');

  // Bob joins via the per-person link: pending, cannot enrol.
  const B = await browser(D + 'bob_mic.wav');
  await B.page.goto(link);
  await B.page.waitForSelector('text=Join The Riveras');
  await B.page.getByLabel('Your name').fill('Bob');
  await B.page.fill('input[type=email]', `bob${stamp}@example.com`);
  await B.page.fill('input[type=password]', 'password123');
  await B.page.click('button:has-text("Join The Riveras")');
  await B.page.waitForSelector("text=Waiting for The Riveras's owner");
  log('[bob] pending after join; enroll page blocked:', (await (await B.page.goto(BASE + '/enroll')).ok()) && await B.page.textContent('.card p'));

  // Leaked-link attacker: the single-use link is spent.
  const C = await browser();
  await C.page.goto(link);
  await C.page.waitForSelector('text=Invite not found');
  log('[leaked link] second use: Invite not found');
  await C.b.close();

  // Alice approves Bob by typing his name (a typo is refused first).
  await A.page.goto(BASE + '/');
  await A.page.waitForSelector('.pending-row');
  await A.page.fill('.pending-row input', 'Bobby');
  await A.page.click('.pending-row button:has-text("Approve")');
  await A.page.waitForSelector('.pending-row .error');
  log('[approve typo] =>', await A.page.textContent('.pending-row .error'));
  await A.page.fill('.pending-row input', 'Bob');
  await A.page.click('.pending-row button:has-text("Approve")');
  await A.page.waitForSelector('.members li >> nth=1');
  await A.page.screenshot({ path: OUT + 'home-after-approve.png', fullPage: true });
  log('[approve] members:', await A.page.$$eval('.members li', l => l.map(x => x.innerText.replace(/\s+/g, ' '))));

  // Bob enrolls now, then re-enrolls (needs password).
  await B.page.goto(BASE + '/enroll');
  log('[bob enroll] =>', await recordEnrollment(B.page));
  await B.page.goto(BASE + '/enroll');
  log('[bob re-enroll with password] =>', await recordEnrollment(B.page, 'password123'));

  // Verification with challenge-response.
  const clone = (phrase) => {
    // Real-time clone attack: YourTTS speaks the challenge phrase in Bob's voice.
    const out = D + `clone_${Date.now()}.wav`;
    execFileSync('/home/user/ttsvenv/bin/python', [D + 'clone_phrase.py', phrase, D + 'bob_mic.wav', out], { stdio: ['ignore', 'ignore', 'inherit'], timeout: 300000 });
    return out;
  };
  await check(A.page, D + 'bob_genuine.wav', 'A-genuine-no-challenge', false);
  await check(A.page, D + 'bob_genuine.wav', 'A-genuine-wrong-words', true);
  await check(A.page, clone, 'C-clone-says-challenge', true);
  await check(A.page, D + 'stranger.wav', 'B-other-person', true);
  await check(A.page, D + 'ai_voice.wav', 'D-ai-voice', false);

  // Second applicant via a new general link: owner REJECTS; the rejected account is detached.
  await A.page.goto(BASE + '/');
  await A.page.click('button:has-text("+ Invite")');
  const link2 = await A.page.inputValue('.invite-link input');
  const M = await browser();
  await M.page.goto(link2);
  await M.page.waitForSelector('text=Join The Riveras');
  await M.page.getByLabel('Your name').fill('Mallory');
  await M.page.fill('input[type=email]', `mallory${stamp}@example.com`);
  await M.page.fill('input[type=password]', 'password123');
  await M.page.click('button:has-text("Join The Riveras")');
  await M.page.waitForSelector("text=Waiting for The Riveras's owner");
  const mTok = await tokenOf(M.page);
  log('[mallory pending] enroll via API =>', (await api(M.page, 'POST', '/challenges', null, mTok)).status, '(403 expected for pending)');
  await A.page.goto(BASE + '/');
  await A.page.waitForSelector('.pending-row');
  A.page.once('dialog', d => d.accept());
  await A.page.click('.pending-row button:has-text("Decline")');
  await A.page.waitForSelector('.pending-row', { state: 'detached' });
  log('[mallory rejected] /me =>', (await api(M.page, 'GET', '/me', null, mTok)).body.member_status);
  // Revoke the general link; it no longer previews.
  await A.page.locator('.invites li').first().locator('text=Revoke').click();
  await A.page.waitForSelector('.invites li', { state: 'detached' });
  await M.page.goto(link2);
  await M.page.waitForSelector('text=Invite not found');
  log('[invite revoked] link2 => Invite not found');
  await M.b.close();

  // Challenge reuse and expiry, driven through the API with a genuine clip.
  const aTok = await tokenOf(A.page);
  const bobId = (await api(A.page, 'GET', '/families/me', null, aTok)).body.members.find(m => m.display_name === 'Bob').id;
  const ch = (await api(A.page, 'POST', `/challenges?claimed_user_id=${bobId}`, null, aTok)).body;
  const verifyApi = async (clipPath, challengeId) => A.page.evaluate(async ({ b64, bobId, challengeId, token }) => {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const fd = new FormData(); fd.append('claimed_user_id', bobId); fd.append('audio', new Blob([bytes], { type: 'audio/wav' }), 'c.wav');
    if (challengeId) fd.append('challenge_id', challengeId);
    const r = await fetch('/api/verify', { method: 'POST', headers: { Authorization: 'Bearer ' + token }, body: fd });
    return { status: r.status, body: await r.json() };
  }, { b64: fs.readFileSync(clipPath).toString('base64'), bobId, challengeId, token: aTok });
  let r = await verifyApi(D + 'bob_genuine.wav', ch.challenge_id);
  log('[challenge first use] =>', r.body.details.challenge_status, '| match', r.body.details.challenge_match);
  r = await verifyApi(D + 'bob_genuine.wav', ch.challenge_id);
  log('[challenge reused] =>', r.body.details.challenge_status);
  const bogus = await verifyApi(D + 'bob_genuine.wav', '00000000-0000-0000-0000-000000000000');
  log('[challenge unknown id] =>', bogus.body.details.challenge_status);
  // Expiry: the API's TTL is 180 s; expire one directly in Postgres, then submit.
  const ch2 = (await api(A.page, 'POST', '/challenges', null, aTok)).body;
  execFileSync('su', ['postgres', '-c', `psql -q -d kinvox -c "update challenges set expires_at = now() - interval '1 second' where id = '${ch2.challenge_id}'"`]);
  r = await verifyApi(D + 'bob_genuine.wav', ch2.challenge_id);
  log('[challenge expired] =>', r.body.details.challenge_status);

  // Degraded audio: 5 dB pink noise over Bob's genuine clip.
  r = await verifyApi(D + 'bob_noisy.wav', null);
  log('[degraded audio] =>', r.body.outcome, '| quality', r.body.details.audio_quality.level, r.body.details.audio_quality.issues, '| blocking', r.body.details.blocking_reasons);
  r = await verifyApi(D + 'short.wav', null);
  log('[too short] =>', r.body.outcome);

  // PIN check still independent.
  await A.page.goto(BASE + '/verify');
  await A.page.waitForSelector('input[placeholder="PIN they said"]');
  await A.page.fill('input[placeholder="PIN they said"]', 'wrong words here');
  await A.page.click('text=Check PIN');
  await A.page.waitForSelector('.pin-card .error');
  await A.page.fill('input[placeholder="PIN they said"]', 'Purple Kettle Friday');
  await A.page.click('text=Check PIN');
  await A.page.waitForSelector('.pin-card .ok-text');
  log('[PIN] wrong rejected, right (case/space-insensitive) accepted');
  // PIN brute force: after 3 wrong guesses the family is locked (429), owner included.
  const codes = [];
  for (let i = 0; i < 4; i++) codes.push((await api(A.page, 'POST', '/families/me/pin/check', { pin: 'wrong guess number' }, aTok)).status);
  const bTok = await tokenOf(B.page);
  codes.push((await api(B.page, 'POST', '/families/me/pin/check', { pin: 'purple kettle friday' }, bTok)).status);
  log('[PIN lockout] statuses (4 wrong by Alice, then Bob with the RIGHT pin):', codes.join(','));

  // Voiceprint deletion + re-enrollment protection (session token alone is not enough to replace).
  log('[re-enroll without password] =>', (await B.page.evaluate(async ({ b64, token }) => {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const fd = new FormData(); fd.append('consent', 'true'); fd.append('audio', new Blob([bytes], { type: 'audio/wav' }), 'e.wav');
    const r = await fetch('/api/voiceprints/enroll', { method: 'POST', headers: { Authorization: 'Bearer ' + token }, body: fd });
    return r.status;
  }, { b64: fs.readFileSync(D + 'bob_mic.wav').toString('base64'), token: bTok })), '(403 expected)');
  await B.page.goto(BASE + '/enroll');
  B.page.once('dialog', d => d.accept());
  await B.page.click('text=Delete my voiceprint');
  await B.page.waitForSelector('h2:has-text("Record your voiceprint")');
  log('[voiceprint deleted] Bob enrolled =', (await api(B.page, 'GET', '/me', null, bTok)).body.enrolled);
  await A.b.close(); await B.b.close();
// --- detector unavailable: run separately with the API started as KINVOX_ANTISPOOF=none (see e2e_unavailable.cjs)

})().catch(e => { console.error(e); process.exit(1); });
