import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildApiSnippet,
  computeMovingAverage,
  deriveCustomHealthUrl,
  filterHistoryItems,
  finalizeVietnameseCaption,
  formatDuration,
  formatFileSize,
  isGradioSpaceUrl,
  parseCaptionResponse,
  parseGradioSseOutput,
  stripDataUrlPrefix,
  validateCustomEndpointUrl,
  validateImageFile,
} from './captionUtils';
import type { HistoryItem } from '../types/caption';

test('validateImageFile accepts supported image types under 10MB', () => {
  assert.deepEqual(
    validateImageFile({ name: 'hanoi.jpg', type: 'image/jpeg', size: 512_000 }),
    { valid: true }
  );
  assert.deepEqual(
    validateImageFile({ name: 'photo.webp', type: 'image/webp', size: 2_400_000 }),
    { valid: true }
  );
});

test('validateImageFile rejects unsupported MIME types, empty files, and oversized images', () => {
  const badType = validateImageFile({ name: 'doc.pdf', type: 'application/pdf', size: 1000 });
  assert.equal(badType.valid, false);

  const empty = validateImageFile({ name: 'empty.png', type: 'image/png', size: 0 });
  assert.equal(empty.valid, false);

  const huge = validateImageFile({ name: 'raw.png', type: 'image/png', size: 12 * 1024 * 1024 });
  assert.equal(huge.valid, false);
});

test('validateCustomEndpointUrl enforces http/https, auto-appends /predict, and derives /health', () => {
  assert.equal(validateCustomEndpointUrl('').valid, false);
  assert.equal(validateCustomEndpointUrl('ftp://example.com/predict').valid, false);
  assert.equal(validateCustomEndpointUrl('not a url').valid, false);

  const ok = validateCustomEndpointUrl('  https://demo.ngrok-free.app/predict  ');
  assert.equal(ok.valid, true);
  assert.equal(ok.normalized, 'https://demo.ngrok-free.app/predict');

  const hfRoot = validateCustomEndpointUrl('https://user-vietcaption.hf.space');
  assert.equal(hfRoot.valid, true);
  assert.equal(hfRoot.normalized, 'https://user-vietcaption.hf.space/predict');

  assert.equal(
    deriveCustomHealthUrl('https://user-vietcaption.hf.space/predict'),
    'https://user-vietcaption.hf.space/health'
  );
  assert.equal(
    deriveCustomHealthUrl('https://user-vietcaption.hf.space'),
    'https://user-vietcaption.hf.space/health'
  );
});

test('formatFileSize and formatDuration format numbers cleanly', () => {
  assert.equal(formatFileSize(512), '512 B');
  assert.equal(formatFileSize(2048), '2.0 KB');
  assert.equal(formatFileSize(1.5 * 1024 * 1024), '1.50 MB');
  assert.equal(formatDuration(450), '450 ms');
  assert.equal(formatDuration(1425), '1.43s');
});

test('filterHistoryItems supports Vietnamese diacritic-insensitive search and style filter', () => {
  const items: HistoryItem[] = [
    {
      id: '1',
      imageName: 'hoi_an.jpg',
      thumbnailSrc: '/a.jpg',
      caption: 'Người phụ nữ đội nón lá đạp xe qua phố cổ Hội An rực rỡ đèn lồng.',
      style: 'natural',
      analysis: {
        subject: 'Người phụ nữ đi xe đạp',
        action: 'Đạp xe trên phố cổ',
        setting: 'Phố cổ Hội An lúc chạng vạng',
        keywords: ['Hội An', 'đèn lồng', 'nón lá'],
      },
      engineUsed: 'cloud',
      modelLabel: 'Vision AI',
      processingMs: 1120,
      createdAt: '2026-11-19T10:00:00.000Z',
    },
    {
      id: '2',
      imageName: 'ca_phe.jpg',
      thumbnailSrc: '/b.jpg',
      caption: 'Ly cà phê phin đang nhỏ giọt trên bàn gỗ vỉa hè.',
      style: 'concise',
      analysis: {
        subject: 'Ly cà phê phin',
        action: 'Nhỏ giọt vào cốc sữa đặc',
        setting: 'Quán vỉa hè Hà Nội',
        keywords: ['cà phê', 'phin nhôm'],
      },
      engineUsed: 'cloud',
      modelLabel: 'Vision AI',
      processingMs: 950,
      createdAt: '2026-11-19T11:00:00.000Z',
    },
  ];

  // Search without diacritics matches accented Vietnamese caption
  assert.equal(filterHistoryItems(items, 'den long', 'all').length, 1);
  assert.equal(filterHistoryItems(items, 'den long', 'all')[0].id, '1');

  // Style filter isolates concise items
  assert.equal(filterHistoryItems(items, '', 'concise').length, 1);
  assert.equal(filterHistoryItems(items, '', 'concise')[0].id, '2');

  // Combined search + mismatched style yields empty
  assert.equal(filterHistoryItems(items, 'den long', 'concise').length, 0);
});

test('computeMovingAverage calculates deterministic rolling averages', () => {
  const smoothed = computeMovingAverage(
    [
      { step: 1, loss: 2.0 },
      { step: 2, loss: 1.0 },
      { step: 3, loss: 0.6 },
    ],
    2
  );
  assert.deepEqual(smoothed, [
    { step: 1, loss: 2.0 },
    { step: 2, loss: 1.5 },
    { step: 3, loss: 0.8 },
  ]);
});

test('parseCaptionResponse validates and normalizes API output', () => {
  const parsed = parseCaptionResponse({
    caption: '  Hai người nông dân đi trên ruộng bậc thang.  ',
    style: 'detailed',
    analysis: {
      subject: 'Hai người nông dân',
      action: 'Đi bộ dọc bờ ruộng',
      setting: 'Sa Pa buổi sáng',
      keywords: ['ruộng bậc thang', '', 'Sa Pa'],
    },
    engineUsed: 'cloud',
    modelLabel: 'Gemini Vision',
    processingMs: 1320.4,
  });

  assert.equal(parsed.caption, 'Hai người nông dân đi trên ruộng bậc thang.');
  assert.equal(parsed.style, 'detailed');
  assert.deepEqual(parsed.analysis.keywords, ['ruộng bậc thang', 'Sa Pa']);
  assert.equal(parsed.processingMs, 1320);

  assert.throws(() => parseCaptionResponse({ caption: '' }));
});

test('buildApiSnippet and stripDataUrlPrefix generate clean strings', () => {
  const curl = buildApiSnippet('curl', 'https://example.com/', 'natural');
  assert.ok(curl.includes('https://example.com/api/caption'));
  assert.ok(curl.includes('style=natural'));

  const py = buildApiSnippet('python', 'http://localhost:3000', 'detailed');
  assert.ok(py.includes('requests.post'));
  assert.ok(py.includes('"style": "detailed"'));

  const stripped = stripDataUrlPrefix('data:image/png;base64,iVBORw0KGgo=');
  assert.deepEqual(stripped, { mimeType: 'image/png', base64: 'iVBORw0KGgo=' });
});

test('isGradioSpaceUrl and parseGradioSseOutput handle ZeroGPU Space streams cleanly', () => {
  assert.equal(isGradioSpaceUrl('https://htd2606-vietcaption-api.hf.space'), true);
  assert.equal(isGradioSpaceUrl('https://htd2606-vietcaption-api.hf.space/predict'), true);
  assert.equal(isGradioSpaceUrl('https://demo.ngrok-free.app/predict'), false);

  const okStream = [
    'event: generating',
    'data: [null]',
    '',
    'event: complete',
    'data: ["Một người phụ nữ đội nón lá đạp xe trên phố cổ Hội An."]',
    '',
  ].join('\n');
  assert.deepEqual(parseGradioSseOutput(okStream), {
    ok: true,
    caption: 'Một người phụ nữ đội nón lá đạp xe trên phố cổ Hội An.',
  });

  const quotaStream = [
    'event: error',
    'data: {"error":"You have exceeded your ZeroGPU runs limit.","title":"ZeroGPU quota exceeded"}',
    '',
  ].join('\n');
  const quotaResult = parseGradioSseOutput(quotaStream);
  assert.equal(quotaResult.ok, false);
  assert.equal(!quotaResult.ok && quotaResult.isQuotaError, true);
  assert.ok(!quotaResult.ok && quotaResult.error.includes('ZeroGPU đã tạm chạm hạn mức'));

  const genericErrStream = ['event: error', 'data: {"message":"Checkpoint missing"}', ''].join('\n');
  assert.deepEqual(parseGradioSseOutput(genericErrStream), {
    ok: false,
    error: 'Checkpoint missing',
  });
});

test('finalizeVietnameseCaption trims truncated trailing fragments to the last complete sentence', () => {
  const truncated =
    'Hình ảnh ghi lại khung cảnh nhộn nhịp của một con phố trong thành phố vào ban đêm. Con đường trơn trượt vì mưa, phản chiếu ánh đèn neon rực rỡ. Những tòa nhà được xây dựng từ gỗ, mái hiên màu vàng mang đến sự tương phản ấm áp với tông màu lạnh của ánh đèn';
  assert.equal(
    finalizeVietnameseCaption(truncated),
    'Hình ảnh ghi lại khung cảnh nhộn nhịp của một con phố trong thành phố vào ban đêm. Con đường trơn trượt vì mưa, phản chiếu ánh đèn neon rực rỡ.'
  );

  const midWordCut =
    'Con phố, với những tòa nhà cao chót vót, là trung tâm của hoạt động. Những người đi bộ đang đi dạo dọc the';
  assert.equal(
    finalizeVietnameseCaption(midWordCut),
    'Con phố, với những tòa nhà cao chót vót, là trung tâm của hoạt động.'
  );

  const alreadyComplete = 'Một ly cà phê sữa phin đang nhỏ giọt trên bàn gỗ vỉa hè Hà Nội.';
  assert.equal(finalizeVietnameseCaption(alreadyComplete), alreadyComplete);

  const singleNoPeriod = 'Hai người nông dân đi trên ruộng bậc thang Sa Pa,';
  assert.equal(
    finalizeVietnameseCaption(singleNoPeriod),
    'Hai người nông dân đi trên ruộng bậc thang Sa Pa.'
  );
});


