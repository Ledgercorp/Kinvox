// Browser E2E for Path A (passkeys + trusted-device confirmation) with Chromium's VIRTUAL
// authenticator (CDP WebAuthn domain). No real hardware or platform authenticator is involved:
// the virtual authenticator behaves like an internal CTAP2 device with user verification.
const { chromium } = require('playwright');
const BASE = 'http://localhost:5173';
const SHOTS = process.env.SHOTS || __dirname + '/shots';
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const PW = 'password123';

async function browser(withAuthenticator) {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 420, height: 900 } });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => log('PAGEERROR', e.message));
  let cdp = null, authenticatorId = null;
  if (withAuthenticator) {
    cdp = await ctx.newCDPSession(page);
    await cdp.send('WebAuthn.enable');
    ({ authenticatorId } = await cdp.send('WebAuthn.addVirtualAuthenticator', {
      options: { protocol: 'ctap2', transport: 'internal', hasResidentKey: true, hasUserVerification: true, isUserVerified: true, automaticPresenceSimulation: true },
    }));
  }
  return { b, ctx, page, cdp, authenticatorId };
}

async function signup(page, { name, email, family, invite }) {
  await page.goto(invite ? invite : BASE + '/signup');
  if (invite) await page.waitForSelector('input[autocomplete=given-name]');
  await page.fill('input[autocomplete=given-name]', name);
  if (family) await page.fill('input[placeholder*="Riveras"]', family);
  await page.fill('input[type=email]', email);
  await page.fill('input[type=password]', PW);
  await page.click(invite ? 'button:has-text("Join")' : 'button.primary');
  await page.waitForURL((u) => !u.pathname.startsWith('/signup') && !u.pathname.startsWith('/join'));
}

(async () => {
  const mom = await browser(false);   // the requester needs no authenticator
  const sam = await browser(true);    // the claimed person owns the (virtual) device
  const results = {};

  await signup(mom.page, { name: 'Mom', email: 'mom.pk@example.com', family: 'Rivera' });
  await mom.page.goto(BASE + '/');
  await mom.page.fill('input[placeholder*="Who is this for"]', 'Sam');
  await mom.page.click('button:has-text("Invite")');
  const link = await mom.page.inputValue('.invite-link input');
  log('invite', link);

  await signup(sam.page, { name: 'Sam', email: 'sam.pk@example.com', invite: link });
  await mom.page.goto(BASE + '/');
  await mom.page.fill('input[placeholder*="Type"]', 'Sam');
  await mom.page.click('button:has-text("Approve")');
  await mom.page.waitForSelector('li:has-text("Sam")');

  // --- Sam adds a trusted device -----------------------------------------------------------
  await sam.page.goto(BASE + '/');
  await sam.page.waitForSelector('[data-testid=trusted-devices]');
  await sam.page.fill('[data-testid=trusted-devices] input[placeholder*="Device name"]', "Sam's phone");
  await sam.page.fill('[data-testid=trusted-devices] input[type=password]', PW);
  await sam.page.click('[data-testid=trusted-devices] button.primary');
  await sam.page.waitForSelector('[data-testid=trusted-devices] li:has-text("Sam\'s phone")', { timeout: 15000 });
  await sam.page.screenshot({ path: SHOTS + '/01_sam_device_added.png' });
  const creds = await sam.cdp.send('WebAuthn.getCredentials', { authenticatorId: sam.authenticatorId });
  results.virtual_credentials = creds.credentials.length;
  log('[sam] virtual authenticator holds', creds.credentials.length, 'credential(s), signCount', creds.credentials[0].signCount);

  // --- Mom asks Sam's device to confirm --------------------------------------------------------
  await mom.page.goto(BASE + '/verify');
  await mom.page.selectOption('select', { label: 'Sam' });
  await mom.page.waitForSelector('[data-testid=device-confirm]');
  await mom.page.click('button:has-text("Ask Sam to confirm")');
  await mom.page.waitForSelector('[data-status=REQUESTED], [data-status=DELIVERED]');
  await mom.page.screenshot({ path: SHOTS + '/02_mom_waiting.png' });

  await sam.page.goto(BASE + '/');
  await sam.page.waitForSelector('[data-testid=verification-inbox]', { timeout: 10000 });
  await sam.page.screenshot({ path: SHOTS + '/03_sam_inbox.png' });
  await mom.page.waitForSelector('[data-status=DELIVERED]', { timeout: 10000 });
  results.delivered_seen = true;
  await sam.page.check('[data-testid=verification-inbox] input[type=checkbox]');
  await sam.page.click('[data-testid=verification-inbox] button:has-text("Yes, it")');
  await sam.page.waitForSelector('[data-testid=verification-inbox] [data-done]', { timeout: 15000 });
  await sam.page.screenshot({ path: SHOTS + '/04_sam_confirmed.png' });
  await mom.page.waitForSelector('[data-status=VERIFIED]', { timeout: 10000 });
  results.mom_sees = await mom.page.textContent('[data-status=VERIFIED] h2');
  results.label = await mom.page.textContent('[data-status=VERIFIED] .path-label');
  await mom.page.screenshot({ path: SHOTS + '/05_mom_confirmed.png', fullPage: true });
  log('[mom]', results.label, '|', results.mom_sees);
  const creds2 = await sam.cdp.send('WebAuthn.getCredentials', { authenticatorId: sam.authenticatorId });
  results.sign_count_after = creds2.credentials[0].signCount;

  // --- a second request, cancelled by Mom: explicit NOT CONFIRMED ------------------------------
  await mom.page.click('button:has-text("Ask again")').catch(() => {});
  await mom.page.waitForSelector('[data-status=REQUESTED], [data-status=DELIVERED]');
  await mom.page.click('button:has-text("Cancel")');
  await mom.page.waitForSelector('[data-status=CANCELLED]');
  results.cancelled_text = (await mom.page.textContent('[data-status=CANCELLED]')).trim().slice(0, 60);
  await mom.page.screenshot({ path: SHOTS + '/06_mom_cancelled.png' });
  await sam.page.reload();
  await sam.page.waitForTimeout(1500);
  results.sam_inbox_after_cancel = await sam.page.$('[data-testid=verification-inbox]') ? 'visible' : 'empty';

  // --- a browser WITHOUT Sam's device cannot answer (attacker with Sam's password) --------------
  const thief = await browser(false);
  await thief.page.goto(BASE + '/login');
  await thief.page.fill('input[type=email]', 'sam.pk@example.com');
  await thief.page.fill('input[type=password]', PW);
  await thief.page.click('button.primary');
  await thief.page.waitForURL(BASE + '/');
  await mom.page.click('button:has-text("Ask again")');
  await mom.page.waitForSelector('[data-status=REQUESTED], [data-status=DELIVERED]');
  await thief.page.waitForSelector('[data-testid=verification-inbox]', { timeout: 10000 });
  await thief.page.check('[data-testid=verification-inbox] input[type=checkbox]');
  await thief.page.click('[data-testid=verification-inbox] button:has-text("Yes, it")');
  // No authenticator in this browser: navigator.credentials.get() never resolves with a credential.
  await thief.page.waitForTimeout(4000);
  results.thief_message = (await thief.page.textContent('[data-testid=verification-inbox] .pending-row > p.small:not(.muted)')).trim();
  results.thief_answered = !!(await thief.page.$('[data-testid=verification-inbox] [data-done]'));
  await thief.page.screenshot({ path: SHOTS + '/07_thief_cannot_answer.png' });
  log('[thief]', results.thief_message);
  await mom.page.waitForTimeout(2500);
  results.mom_status_after_thief = await mom.page.getAttribute('[data-status]', 'data-status');
  await mom.page.click('button:has-text("Cancel")').catch(() => {});

  // --- passkey sign-in (purpose: login, separate from call verification) -------------------------
  await sam.page.evaluate(() => localStorage.clear());
  await sam.page.goto(BASE + '/login');
  await sam.page.fill('input[type=email]', 'sam.pk@example.com');
  await sam.page.click('button:has-text("passkey")');
  await sam.page.waitForURL(BASE + '/', { timeout: 15000 });
  results.passkey_login = 'ok';
  await sam.page.screenshot({ path: SHOTS + '/08_sam_passkey_login.png' });

  // --- device removal ---------------------------------------------------------------------------
  sam.page.on('dialog', (d) => d.accept(PW));
  await sam.page.click('[data-testid=trusted-devices] button:has-text("Remove")');
  await sam.page.waitForSelector('[data-testid=trusted-devices] .pill.warn', { timeout: 10000 });
  await mom.page.reload();
  await mom.page.waitForSelector('select option:has-text("Sam")', { state: 'attached' });
  results.after_removal = await mom.page.$eval('select option:has-text("Sam")', (o) => ({ label: o.textContent, disabled: o.disabled }));
  await mom.page.screenshot({ path: SHOTS + '/09_mom_after_removal.png' });

  console.log(JSON.stringify(results, null, 1));
  await Promise.all([mom.b.close(), sam.b.close(), thief.b.close()]);
})().catch((e) => { console.error('FAILED', e); process.exit(1); });
