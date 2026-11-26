import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_CUSTOM_ENDPOINT,
  buildApiSnippet,
  computeMovingAverage,
  deriveCustomHealthUrl,
  extractEndpointHostLabel,
  filterHistoryItems,
  finalizeVietnameseCaption,
  formatDuration,
  formatFileSize,
  isGradioSpaceUrl,
  parseApiJsonResponse,
  parseCaptionResponse,
  parseGradioSseOutput,
  resolveCustomEndpoint,
  resolveTabFromSearch,
  selectVietnameseSpeechVoice,
  splitTextForTts,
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

  const droppedHeartbeatStream = ['event: heartbeat', 'data: null', ''].join('\n');
  const droppedResult = parseGradioSseOutput(droppedHeartbeatStream);
  assert.equal(droppedResult.ok, false);
  assert.equal(!droppedResult.ok && droppedResult.isConnectionDrop, true);
  assert.ok(!droppedResult.ok && droppedResult.error.includes('bị ngắt giữa chừng'));

  const emptyCompleteStream = ['event: complete', 'data: [""]', ''].join('\n');
  const emptyComplete = parseGradioSseOutput(emptyCompleteStream);
  assert.equal(emptyComplete.ok, false);
});

test('resolveCustomEndpoint, resolveTabFromSearch, extractEndpointHostLabel, and parseApiJsonResponse guard state', () => {
  assert.equal(resolveCustomEndpoint(null), DEFAULT_CUSTOM_ENDPOINT);
  assert.equal(resolveCustomEndpoint(''), DEFAULT_CUSTOM_ENDPOINT);
  assert.equal(resolveCustomEndpoint('not-a-url'), DEFAULT_CUSTOM_ENDPOINT);
  assert.equal(
    resolveCustomEndpoint(' https://demo-space.hf.space '),
    'https://demo-space.hf.space'
  );

  assert.equal(resolveTabFromSearch(''), 'studio');
  assert.equal(resolveTabFromSearch('?view=history'), 'history');
  assert.equal(resolveTabFromSearch('?view=api'), 'api');
  assert.equal(resolveTabFromSearch('?view=architecture'), 'architecture');
  assert.equal(resolveTabFromSearch('?view=unknown'), 'studio');

  assert.equal(
    extractEndpointHostLabel('https://htd2606-vietcaption-api.hf.space/predict'),
    'htd2606-vietcaption-api.hf.space'
  );

  // HTTP 200 with HTML or empty body (proxy reconnect) must NOT look like empty caption
  const htmlProxy = parseApiJsonResponse(200, 'text/html; charset=utf-8', '<html>Reloading</html>');
  assert.equal(htmlProxy.ok, false);
  assert.equal(!htmlProxy.ok && htmlProxy.retryable, true);
  assert.ok(!htmlProxy.ok && htmlProxy.error.includes('không phải JSON'));

  const emptyBody200 = parseApiJsonResponse(200, 'application/json', '');
  assert.equal(emptyBody200.ok, false);
  assert.equal(!emptyBody200.ok && emptyBody200.retryable, true);

  // HTTP 503 with server error message is retryable
  const gw503 = parseApiJsonResponse(503, 'application/json', '{"error":"Gateway timeout"}');
  assert.equal(gw503.ok, false);
  assert.equal(!gw503.ok && gw503.retryable, true);
  assert.equal(!gw503.ok && gw503.error, 'Gateway timeout');

  // HTTP 400 validation error is not retryable
  const bad400 = parseApiJsonResponse(400, 'application/json', '{"error":"URL không hợp lệ"}');
  assert.equal(bad400.ok, false);
  assert.equal(!bad400.ok && bad400.retryable, false);

  // Valid HTTP 200 JSON succeeds
  const valid200 = parseApiJsonResponse(200, 'application/json', '{"caption":"Ảnh đẹp."}');
  assert.deepEqual(valid200, { ok: true, data: { caption: 'Ảnh đẹp.' } });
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

test('HF Spaces app.py and FastAPI inference_api.py enforce Kaggle parity and equal GPU/CPU max length', async () => {
  const { HF_SPACES_APP_PY, HF_SPACES_REQUIREMENTS, FASTAPI_INFERENCE_SCRIPT } = await import(
    '../data/inferenceTemplate'
  );

  // ZeroGPU uses fp16 base + unmerged fp32 LoRA + fp32 norm/projector + sdpa + autocast fp16
  assert.ok(HF_SPACES_APP_PY.includes('torch.float16'));
  assert.ok(HF_SPACES_APP_PY.includes('attn_implementation="sdpa"'));
  assert.ok(HF_SPACES_APP_PY.includes('_load_verified_lora(base_lm, merge_to_dtype=None)'));
  assert.ok(HF_SPACES_APP_PY.includes('torch.autocast("cuda", dtype=torch.float16)'));
  assert.ok(HF_SPACES_APP_PY.includes('"[SHA256]'));

  // CPU fallback shares identical MAX_TOKENS_BY_STYLE (no reduced MAX_TOKENS_BY_STYLE_CPU cap)
  assert.ok(HF_SPACES_APP_PY.includes('"detailed": 256'));
  assert.equal(HF_SPACES_APP_PY.includes('MAX_TOKENS_BY_STYLE_CPU'), false);
  assert.ok(HF_SPACES_APP_PY.includes('merge_to_dtype=torch.bfloat16'));

  // Only trims trailing sentence when hitting max_new_tokens ceiling
  assert.ok(HF_SPACES_APP_PY.includes('if len(token_ids) >= max_new_tokens:'));

  // Requirements stay compatible with Gradio 6.x on HF Spaces
  assert.ok(HF_SPACES_REQUIREMENTS.includes('transformers>=5.0.0'));

  // FastAPI keeps identical TRAIN_PROMPT across all 3 styles and matches Kaggle QLoRA setup
  assert.ok(FASTAPI_INFERENCE_SCRIPT.includes('prepare_model_for_kbit_training'));
  assert.ok(FASTAPI_INFERENCE_SCRIPT.includes('"detailed": TRAIN_PROMPT'));
  assert.ok(FASTAPI_INFERENCE_SCRIPT.includes('"concise": TRAIN_PROMPT'));
  assert.ok(FASTAPI_INFERENCE_SCRIPT.includes('"detailed": 256'));
});

test('splitTextForTts chunks long Vietnamese captions cleanly under max length', () => {
  assert.deepEqual(splitTextForTts('   '), []);
  assert.deepEqual(splitTextForTts('Một câu ngắn.'), ['Một câu ngắn.']);

  const longCaption =
    'Trong ảnh, một chàng trai trẻ đang đứng trên vỉa hè, quay lưng về phía máy ảnh. Trang phục của anh ấy bao gồm áo sơ mi trắng và quần đen, tạo thêm vẻ ngoài giản dị nhưng đầy phong cách cho hình ảnh. Phông nền của bức ảnh là bức tường màu xám, mang lại sự tương phản rõ rệt với trang phục sáng màu.';
  const chunks = splitTextForTts(longCaption, 140);
  assert.ok(chunks.length >= 3);
  for (const chunk of chunks) {
    assert.ok(chunk.length <= 140, `Chunk exceeded limit: ${chunk.length}`);
  }
  assert.equal(chunks.join(' '), longCaption);
});

test('selectVietnameseSpeechVoice picks Vietnamese voice and never falls back to English', () => {
  const englishOnly = [
    { name: 'Microsoft David - English (United States)', lang: 'en-US' },
    { name: 'Google US English', lang: 'en-US' },
  ];
  assert.equal(selectVietnameseSpeechVoice(englishOnly), null);

  const mixed = [
    { name: 'Microsoft David - English (United States)', lang: 'en-US' },
    { name: 'Microsoft An - Vietnamese (Vietnam)', lang: 'vi-VN' },
    { name: 'Microsoft HoaiMy Online (Natural) - Vietnamese', lang: 'vi-VN' },
  ];
  const chosen = selectVietnameseSpeechVoice(mixed);
  assert.equal(chosen?.name, 'Microsoft HoaiMy Online (Natural) - Vietnamese');
});


