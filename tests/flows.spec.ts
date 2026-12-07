import { expect, test } from '@playwright/test';
import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';

async function circularFundusFixture(page: import('@playwright/test').Page, underexposed = false, jfif = false) {
  const pixels = await page.evaluate(({ dark, jpeg }) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 300;
    const context = canvas.getContext('2d')!;
    context.fillStyle = 'black';
    context.fillRect(0, 0, 300, 300);
    context.beginPath();
    context.arc(150, 150, 120, 0, 2 * Math.PI);
    context.clip();
    context.fillStyle = dark ? 'rgb(29,29,29)' : 'rgb(100,98,96)';
    context.fillRect(0, 0, 300, 300);
    context.fillStyle = dark ? 'rgb(41,41,41)' : 'rgb(138,129,117)';
    for (let x = 0; x < 300; x += 24) context.fillRect(x, 0, 11, 300);
    return canvas.toDataURL(jpeg ? 'image/jpeg' : 'image/png', 0.95).split(',')[1];
  }, { dark: underexposed, jpeg: jfif });
  return { name: jfif ? 'circular-fundus-fixture.jfif' : 'circular-fundus-fixture.png',
    mimeType: jfif ? 'application/octet-stream' : 'image/png', buffer: Buffer.from(pixels, 'base64') };
}

test('desktop user flow with upload, analysis, mobile navigation and a PDF', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 950 });
  const configuration = await page.request.get('/api/config');
  expect(await configuration.json()).toMatchObject({ demo: true });
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'Sign in', exact: true })).toHaveAttribute('href', '/login?next=user');
  await expect(page.getByRole('heading', { name: 'A clearer view of your retinal screening.' })).toBeVisible();
  await expect(page.getByRole('list', { name: 'Diabetic retinopathy grades' }).getByRole('listitem')).toHaveCount(5);
  const heatmap = page.getByRole('img', { name: /Illustrative Grad-CAM heatmap/ });
  await expect(heatmap).toHaveAttribute('src', '/gradcam-reference.png');
  expect((await readFile('public/gradcam-reference.png')).readUInt32BE(16)).toBe(642);
  await page.getByText('Does 72% confidence mean 72% accuracy?', { exact: true }).click();
  await expect(page.getByText(/Accuracy measures how often/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.setViewportSize({ width: 1440, height: 950 });
  await page.screenshot({ path: info.outputPath('landing-desktop.png'), fullPage: true });
  await page.getByRole('link', { name: 'Create account', exact: true }).click();
  await page.getByLabel('Name', { exact: true }).fill('Test Member');
  await page.getByLabel('Email').fill(randomUUID() + '@example.test');
  await page.getByLabel('Password', { exact: true }).fill('test-password-123');
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByRole('heading', { name: 'Welcome, Test Member' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'No screenings yet' })).toBeVisible();
  await page.goto('/admin/audit');
  await expect(page).toHaveURL(/\/dashboard$/);
  await page.getByRole('link', { name: 'Upload Fundus Image' }).first().click();
  await page.locator('input[type=file]').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('invalid') });
  await expect(page.getByRole('alert').getByText('File validation · Fail')).toBeVisible();
  await page.locator('input[type=file]').setInputFiles(await circularFundusFixture(page, false, true));
  await expect(page.getByAltText('Selected fundus image preview')).toBeVisible();
  await page.getByRole('combobox', { name: 'Eye', exact: true }).selectOption('left');
  await page.getByRole('checkbox').check();
  await expect(page.getByText(/^(Good|Enhanced and accepted)$/)).toBeVisible();
  await expect(page.getByText('File validation · Pass')).toBeVisible();
  await expect(page.getByText('Fundus check · Pass')).toBeVisible();
  await expect(page.getByText('Quality metrics · Pass')).toBeVisible();
  await page.getByRole('button', { name: 'Continue to screening' }).click();
  await expect(page.getByRole('heading', { name: 'Screening overview' })).toBeVisible();
  await expect(page.getByText('Model unavailable', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'DINOv2 Result' }).click();
  await expect(page.getByText('No DINOv2 result was saved for this screening.')).toBeVisible();
  await page.getByRole('button', { name: 'EfficientNet-B1 Result' }).click();
  await expect(page.getByText(/No EfficientNet-B1 result was saved/)).toBeVisible();
  await page.getByRole('button', { name: 'CNN Result' }).click();
  await expect(page.getByText('No trained disease model is configured.', { exact: false })).toBeVisible();
  await page.getByRole('link', { name: 'Detailed analysis' }).click();
  await expect(page.getByAltText('Original uploaded fundus image')).toBeVisible();
  await page.getByRole('button', { name: 'Grad-CAM' }).click();
  await expect(page.getByText('Grad-CAM heatmap unavailable.', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Lesion analysis' }).click();
  await expect(page.getByText('Lesion analysis unavailable.')).toBeVisible();
  await page.getByRole('link', { name: 'Preview report' }).click();
  await expect(page.getByRole('heading', { name: 'Report preview' })).toBeVisible();
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('link', { name: 'Download PDF' }).click()]);
  expect((await readFile((await download.path())!)).subarray(0, 5).toString()).toBe('%PDF-');

  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole('link', { name: 'Dashboard', exact: true })).toBeHidden();
  await page.getByRole('button', { name: 'Menu' }).click();
  await page.getByRole('link', { name: 'Dashboard', exact: true }).click();
  await expect(page.getByText('Model unavailable', { exact: true }).first()).toBeVisible();
  await page.getByRole('button', { name: 'Open demo case' }).click();
  await expect(page.getByText('Grade 2 · Moderate non-proliferative DR')).toBeVisible();
  await expect(page.getByText('DEMO — NOT A CLINICAL REPORT.', { exact: false })).toBeVisible();
  await page.getByRole('link', { name: 'Detailed analysis' }).click();
  await expect(page.getByText('79%', { exact: true }).first()).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: info.outputPath('analysis-mobile.png'), fullPage: true });

  await page.goto('/upload');
  const flatImage = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 300;
    const context = canvas.getContext('2d')!;
    context.fillStyle = 'black';
    context.fillRect(0, 0, 300, 300);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await page.locator('input[type=file]').setInputFiles({ name: 'dark.png', mimeType: 'image/png', buffer: Buffer.from(flatImage, 'base64') });
  await page.getByRole('combobox', { name: 'Eye', exact: true }).selectOption('right');
  await page.getByRole('checkbox').check();
  await expect(page.getByText('Image not suitable', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Continue to screening' })).toBeDisabled();
  await page.locator('input[type=file]').setInputFiles(await circularFundusFixture(page, true));
  await expect(page.getByText('Enhanced and accepted', { exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Image after enhancement' })).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'Before' })).toBeVisible();
  await page.getByRole('button', { name: 'View original', exact: true }).click();
  await expect(page.getByRole('img', { name: 'Image after enhancement' })).toBeHidden();
  await page.getByRole('button', { name: 'Compare images', exact: true }).click();
  await expect(page.getByRole('img', { name: 'Image after enhancement' })).toBeVisible();
  await expect(page).toHaveURL(/\/upload$/);

  await page.goto('/profile');
  await page.getByLabel('Display name').fill('Updated Member');
  await page.getByRole('button', { name: 'Save profile' }).click();
  await expect(page.getByText('Profile saved.')).toBeVisible();
  await page.getByLabel('Feedback', { exact: true }).fill('FYP test feedback');
  await page.getByRole('button', { name: 'Submit feedback' }).click();
  await expect(page.getByText('Feedback submitted.')).toBeVisible();
  await page.getByRole('checkbox', { name: 'Hide screening activity on my dashboard in this browser' }).check();
  await page.goto('/dashboard');
  await expect(page.getByRole('heading', { name: 'Screening activity is hidden on this dashboard' })).toBeVisible();
  await page.goto('/reports');
  await expect(page.getByRole('heading', { name: 'Reports & history' })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'Rejected', exact: true })).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('technical admin searches, suspends a user, and saves upload settings', async ({ page, request }) => {
  const target = randomUUID() + '@example.test';
  const registered = await request.post('/api/auth/register', { data: { name: 'Role test account', email: target, password: 'test-password-123' } });
  expect(registered.status()).toBe(201);
  const screening = await request.post('/api/screenings', { multipart: {
    file: await circularFundusFixture(page),
    eye: 'left', consent: 'true',
  } });
  expect(screening.status()).toBe(201);
  const { id } = await screening.json();
  await page.goto('/');
  await page.getByRole('link', { name: 'Admin Panel', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Admin sign in' })).toBeVisible();
  await page.getByLabel('Email').fill('admin@example.test');
  await page.getByLabel('Password', { exact: true }).fill(process.env.RETINACARE_TEST_PASSWORD!);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('heading', { name: 'Admin dashboard' })).toBeVisible();
  await expect(page.getByText('Total user screenings', { exact: true })).toBeVisible();
  const landingSession = page.waitForResponse(response => response.url().endsWith('/api/me'));
  await page.goto('/');
  expect(await (await landingSession).json()).toMatchObject({ role: 'admin' });
  await expect(page.getByRole('link', { name: 'Create account', exact: true })).toHaveAttribute('href', '/register');
  await expect(page.getByRole('link', { name: 'Start Screening' })).toHaveAttribute('href', '/register');
  await page.goto('/admin/screenings/' + id);
  await expect(page.getByRole('heading', { name: 'Screening details' })).toBeVisible();
  await expect(page.getByText(target, { exact: false })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Download CNN PDF' })).toBeVisible();
  const nav = page.getByRole('navigation', { name: 'Workspace navigation' });
  await nav.getByRole('link', { name: 'User management' }).click();
  await page.getByRole('searchbox', { name: 'Search accounts' }).fill(target);
  await page.getByRole('link', { name: 'Open account' }).click();
  await expect(page.getByRole('textbox', { name: 'Role', exact: true })).toHaveValue('User');
  await page.getByRole('combobox', { name: 'Account status', exact: true }).selectOption('suspended');
  await page.getByRole('button', { name: 'Save account' }).click();
  await expect(page.getByText('Account saved.')).toBeVisible();
  await page.reload();
  await expect(page.getByRole('combobox', { name: 'Account status', exact: true })).toHaveValue('suspended');
  expect((await request.get('/api/me')).status()).toBe(401);
  for (const title of ['User management', 'Screening management', 'Feedback management', 'Model comparison', 'System settings']) {
    await nav.getByRole('link', { name: title }).click();
    await expect(page.getByRole('heading', { name: title })).toBeVisible();
    if (title === 'Model comparison') await expect(page.getByRole('cell', { name: 'EfficientNet-B1', exact: true })).toBeVisible();
  }
  const uploads = page.getByRole('checkbox', { name: 'Allow new image uploads' });
  await uploads.uncheck();
  await page.getByRole('button', { name: 'Save settings' }).click();
  await expect(page.getByText('Settings saved.')).toBeVisible();
  await page.reload();
  await expect(uploads).not.toBeChecked();
  await uploads.check();
  await page.getByRole('button', { name: 'Save settings' }).click();
  await expect(page.getByText('Settings saved.')).toBeVisible();
  await nav.getByRole('link', { name: 'Audit logs' }).click();
  await expect(page.getByRole('heading', { name: 'Audit logs' })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'Uploads paused' })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'Account updated' })).toBeVisible();
  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible();
});

