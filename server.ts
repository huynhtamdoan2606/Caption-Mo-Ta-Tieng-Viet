import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import {
  FASTAPI_INFERENCE_SCRIPT,
  HF_SPACES_APP_PY,
  HF_SPACES_DOCKERFILE,
  HF_SPACES_REQUIREMENTS,
} from './src/data/inferenceTemplate.ts';
import {
  ALLOWED_IMAGE_MIME_TYPES,
  DEFAULT_CUSTOM_ENDPOINT,
  MAX_IMAGE_SIZE_BYTES,
  deriveCustomHealthUrl,
  finalizeVietnameseCaption,
  isGradioSpaceUrl,
  parseGradioSseOutput,
  splitTextForTts,
  stripDataUrlPrefix,
  validateCustomEndpointUrl,
} from './src/utils/captionUtils.ts';
import type { CaptionStyle } from './src/types/caption.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_IMAGE_SIZE_BYTES,
  },
});

async function sleep(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableGradioStatus(status?: number): boolean {
  return status === 408 || status === 502 || status === 503 || status === 504;
}

async function uploadImageToGradioSpace(
  spaceOrigin: string,
  imageBuffer: Buffer,
  mimeType: string,
  fileName: string,
  signal: AbortSignal
): Promise<string> {
  let lastError: Error | null = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (attempt > 0) {
      await sleep(1500);
    }
    try {
      const uploadForm = new FormData();
      const uint8 = new Uint8Array(imageBuffer);
      const blob = new Blob([uint8], { type: mimeType });
      uploadForm.append('files', blob, fileName || 'image.jpg');

      const uploadRes = await fetch(`${spaceOrigin}/gradio_api/upload`, {
        method: 'POST',
        body: uploadForm,
        signal,
      });
      if (!uploadRes.ok) {
        const errText = await uploadRes.text().catch(() => '');
        lastError = new Error(
          `Không thể tải ảnh lên Hugging Face Space (HTTP ${uploadRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`
        );
        if (isRetryableGradioStatus(uploadRes.status) && attempt === 0) {
          continue;
        }
        throw lastError;
      }
      const uploadedPaths = (await uploadRes.json().catch(() => null)) as unknown;
      const remotePath =
        Array.isArray(uploadedPaths) && typeof uploadedPaths[0] === 'string'
          ? uploadedPaths[0]
          : '';
      if (!remotePath) {
        throw new Error('Hugging Face Space không trả về đường dẫn tệp sau khi tải ảnh lên.');
      }
      return remotePath;
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        throw err;
      }
      lastError =
        err instanceof Error
          ? err
          : new Error('Lỗi mạng khi tải ảnh lên Hugging Face Space.');
      if (attempt === 0) {
        continue;
      }
    }
  }
  throw lastError || new Error('Không thể tải ảnh lên Hugging Face Space.');
}

async function invokeGradioPredictEndpoint(
  spaceOrigin: string,
  endpointName: 'predict' | 'predict_cpu',
  remotePath: string,
  style: CaptionStyle,
  signal: AbortSignal
): Promise<
  | { ok: true; caption: string }
  | {
      ok: false;
      error: string;
      isQuotaError?: boolean;
      isConnectionDrop?: boolean;
      status?: number;
    }
> {
  try {
    const callRes = await fetch(`${spaceOrigin}/gradio_api/call/${endpointName}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        data: [
          {
            path: remotePath,
            meta: { _type: 'gradio.FileData' },
          },
          style,
        ],
      }),
      signal,
    });
    if (!callRes.ok) {
      const errText = await callRes.text().catch(() => '');
      return {
        ok: false,
        status: callRes.status,
        isConnectionDrop: isRetryableGradioStatus(callRes.status),
        error: `Không gọi được hàm /${endpointName} trên Space (HTTP ${callRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`,
      };
    }
    const callData = (await callRes.json().catch(() => ({}))) as { event_id?: string };
    if (!callData.event_id) {
      return {
        ok: false,
        isConnectionDrop: true,
        error: `Hugging Face Space không trả về event_id cho /${endpointName}.`,
      };
    }

    const streamRes = await fetch(
      `${spaceOrigin}/gradio_api/call/${endpointName}/${callData.event_id}`,
      {
        method: 'GET',
        headers: { Accept: 'text/event-stream' },
        signal,
      }
    );
    if (!streamRes.ok) {
      const errText = await streamRes.text().catch(() => '');
      return {
        ok: false,
        status: streamRes.status,
        isConnectionDrop: isRetryableGradioStatus(streamRes.status),
        error: `Lỗi đọc kết quả từ /${endpointName} (HTTP ${streamRes.status})${errText ? `: ${errText.slice(0, 160)}` : ''}`,
      };
    }
    const rawSse = await streamRes.text();
    return parseGradioSseOutput(rawSse);
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw err;
    }
    return {
      ok: false,
      isConnectionDrop: true,
      error:
        'Kết nối tới Hugging Face Space bị gián đoạn đột ngột trong lúc sinh mô tả. Vui lòng thử lại.',
    };
  }
}

async function generateWithGradioSpace(
  spaceOrigin: string,
  imageBuffer: Buffer,
  mimeType: string,
  fileName: string,
  style: CaptionStyle
) {
  const startedAt = Date.now();
  const controller = new AbortController();
  // 240 giây để đảm bảo cả lượt CPU dự phòng đầy đủ 256 token hoàn tất trọn vẹn
  const timeoutId = setTimeout(() => controller.abort(), 240_000);

  try {
    // Step 1: Upload image file to Gradio Space (/gradio_api/upload)
    let remotePath = await uploadImageToGradioSpace(
      spaceOrigin,
      imageBuffer,
      mimeType,
      fileName,
      controller.signal
    );

    // Step 2: Try fast ZeroGPU endpoint first (/gradio_api/call/predict) with 1 retry on transient drop
    let usedCpuFallback = false;
    let parsedSse = await invokeGradioPredictEndpoint(
      spaceOrigin,
      'predict',
      remotePath,
      style,
      controller.signal
    );

    if (!parsedSse.ok && parsedSse.isConnectionDrop) {
      await sleep(1500);
      remotePath = await uploadImageToGradioSpace(
        spaceOrigin,
        imageBuffer,
        mimeType,
        fileName,
        controller.signal
      );
      parsedSse = await invokeGradioPredictEndpoint(
        spaceOrigin,
        'predict',
        remotePath,
        style,
        controller.signal
      );
    }

    // Step 3: If ZeroGPU hits hourly free quota, seamlessly fall back to unlimited CPU (/predict_cpu)
    if (!parsedSse.ok && parsedSse.isQuotaError) {
      let cpuResult = await invokeGradioPredictEndpoint(
        spaceOrigin,
        'predict_cpu',
        remotePath,
        style,
        controller.signal
      );
      if (!cpuResult.ok && cpuResult.isConnectionDrop) {
        await sleep(1500);
        remotePath = await uploadImageToGradioSpace(
          spaceOrigin,
          imageBuffer,
          mimeType,
          fileName,
          controller.signal
        );
        cpuResult = await invokeGradioPredictEndpoint(
          spaceOrigin,
          'predict_cpu',
          remotePath,
          style,
          controller.signal
        );
      }
      if (cpuResult.ok) {
        parsedSse = cpuResult;
        usedCpuFallback = true;
      } else if (cpuResult.status === 404) {
        // Space still runs older app.py without /predict_cpu
        throw new Error(parsedSse.error);
      } else {
        throw new Error(cpuResult.error);
      }
    }

    if (!parsedSse.ok) {
      throw new Error(parsedSse.error);
    }

    const finalCaption = finalizeVietnameseCaption(parsedSse.caption);
    if (!finalCaption) {
      throw new Error('Hugging Face Space trả về câu mô tả trống. Vui lòng thử lại.');
    }

    return {
      caption: finalCaption,
      style,
      analysis: {
        subject: 'Sinh trực tiếp từ checkpoint CLIP + Qwen2.5',
        action: usedCpuFallback
          ? 'Giải mã tự hồi quy trên CPU dự phòng (cùng độ dài tối đa 256 token)'
          : 'Giải mã tự hồi quy trên Hugging Face ZeroGPU (fp16 + LoRA fp32)',
        setting: 'Đầu vào chuẩn hóa 336×336',
        keywords: usedCpuFallback
          ? ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA', 'HF CPU · 256 tok']
          : ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA fp32', 'ZeroGPU'],
      },
      engineUsed: 'custom' as const,
      modelLabel: usedCpuFallback
        ? 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA (HF Space CPU · cùng độ dài 256 token)'
        : 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA fp32 (ZeroGPU fp16)',
      processingMs: Date.now() - startedAt,
      createdAt: new Date().toISOString(),
    };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(
        'Kết nối tới Hugging Face Space quá thời gian chờ (240 giây). Nếu Space vừa khởi động lại hoặc đang chạy CPU dự phòng 256 token, vui lòng thử lại sau ít phút.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function generateWithCustomEndpoint(
  endpointUrl: string,
  imageBuffer: Buffer,
  mimeType: string,
  fileName: string,
  style: CaptionStyle
) {
  const urlCheck = validateCustomEndpointUrl(endpointUrl);
  if (!urlCheck.valid || !urlCheck.normalized) {
    throw new Error(urlCheck.error || 'URL API tùy chỉnh không hợp lệ.');
  }

  const parsedUrl = new URL(urlCheck.normalized);
  if (isGradioSpaceUrl(urlCheck.normalized)) {
    return generateWithGradioSpace(parsedUrl.origin, imageBuffer, mimeType, fileName, style);
  }

  const startedAt = Date.now();
  const formData = new FormData();
  const uint8 = new Uint8Array(imageBuffer);
  const blob = new Blob([uint8], { type: mimeType });
  formData.append('file', blob, fileName || 'image.jpg');
  formData.append('style', style);

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 95_000);

  try {
    const upstream = await fetch(urlCheck.normalized, {
      method: 'POST',
      headers: {
        'ngrok-skip-browser-warning': 'true',
      },
      body: formData,
      signal: controller.signal,
    });

    if (!upstream.ok) {
      const errBody = await upstream.text().catch(() => '');
      throw new Error(
        `Máy chủ checkpoint phản hồi lỗi HTTP ${upstream.status}${errBody ? `: ${errBody.slice(0, 180)}` : ''}`
      );
    }

    const data = (await upstream.json()) as Record<string, unknown>;
    const rawCaption = typeof data.caption === 'string' ? data.caption.trim() : '';
    const caption = finalizeVietnameseCaption(rawCaption);
    if (!caption) {
      throw new Error('Máy chủ checkpoint không trả về trường "caption" hợp lệ.');
    }

    const rawAnalysis =
      data.analysis && typeof data.analysis === 'object'
        ? (data.analysis as Record<string, unknown>)
        : {};

    return {
      caption,
      style,
      analysis: {
        subject:
          typeof rawAnalysis.subject === 'string' && rawAnalysis.subject.trim()
            ? rawAnalysis.subject.trim()
            : 'Sinh trực tiếp từ checkpoint CLIP + Qwen2.5',
        action:
          typeof rawAnalysis.action === 'string' && rawAnalysis.action.trim()
            ? rawAnalysis.action.trim()
            : 'Giải mã tự hồi quy (greedy decoding)',
        setting:
          typeof rawAnalysis.setting === 'string' && rawAnalysis.setting.trim()
            ? rawAnalysis.setting.trim()
            : 'Đầu vào chuẩn hóa 336×336',
        keywords: Array.isArray(rawAnalysis.keywords)
          ? rawAnalysis.keywords.filter((item): item is string => typeof item === 'string')
          : ['CLIP ViT-L/14', 'Qwen2.5-1.5B', 'LoRA'],
      },
      engineUsed: 'custom' as const,
      modelLabel:
        typeof data.modelLabel === 'string' && data.modelLabel.trim()
          ? data.modelLabel.trim()
          : 'CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA',
      processingMs:
        typeof data.processingMs === 'number' ? data.processingMs : Date.now() - startedAt,
      createdAt: new Date().toISOString(),
    };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(
        'Kết nối tới máy chủ checkpoint quá thời gian chờ (95 giây). Nếu máy chủ vừa khởi động, vui lòng thử lại.'
      );
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'vietcaption-api',
      supportedStyles: ['natural', 'detailed', 'concise'],
      engine: 'checkpoint-api',
      defaultEndpoint: process.env.CUSTOM_CHECKPOINT_ENDPOINT || DEFAULT_CUSTOM_ENDPOINT,
    });
  });

  app.post('/api/tts', async (req, res) => {
    const rawText = typeof req.body?.text === 'string' ? req.body.text.trim() : '';
    if (!rawText) {
      res.status(400).json({ error: 'Thiếu nội dung tiếng Việt cần đọc.' });
      return;
    }
    if (rawText.length > 2000) {
      res.status(400).json({ error: 'Nội dung đọc quá dài (tối đa 2000 ký tự).' });
      return;
    }

    const chunks = splitTextForTts(rawText, 180).slice(0, 15);
    if (chunks.length === 0) {
      res.status(400).json({ error: 'Nội dung đọc không hợp lệ.' });
      return;
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 20_000);

    try {
      const audioBuffers: Buffer[] = [];
      for (const chunk of chunks) {
        const ttsUrl =
          `https://translate.googleapis.com/translate_tts?ie=UTF-8&tl=vi&client=tw-ob&q=${encodeURIComponent(chunk)}`;
        const upstream = await fetch(ttsUrl, {
          method: 'GET',
          headers: {
            'User-Agent':
              'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
            Accept: 'audio/mpeg, audio/*;q=0.9',
          },
          signal: controller.signal,
        });
        if (!upstream.ok) {
          throw new Error(`Dịch vụ đọc tiếng Việt phản hồi HTTP ${upstream.status}.`);
        }
        const arrBuf = await upstream.arrayBuffer();
        if (arrBuf.byteLength > 0) {
          audioBuffers.push(Buffer.from(arrBuf));
        }
      }

      if (audioBuffers.length === 0) {
        throw new Error('Không nhận được dữ liệu âm thanh tiếng Việt.');
      }

      const combinedAudio = Buffer.concat(audioBuffers);
      res.setHeader('Content-Type', 'audio/mpeg');
      res.setHeader('Content-Length', String(combinedAudio.length));
      res.setHeader('Cache-Control', 'private, max-age=3600');
      res.send(combinedAudio);
    } catch (err) {
      const msg =
        err instanceof Error && err.name === 'AbortError'
          ? 'Quá thời gian tải giọng đọc tiếng Việt.'
          : 'Không thể tạo giọng đọc tiếng Việt từ máy chủ lúc này.';
      res.status(502).json({ error: msg });
    } finally {
      clearTimeout(timeoutId);
    }
  });

  app.get('/api/inference-template', (_req, res) => {
    res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="inference_api.py"');
    res.send(FASTAPI_INFERENCE_SCRIPT);
  });

  app.get('/api/hf-template/:file', (req, res) => {
    const file = req.params.file;
    const files: Record<string, { content: string; contentType: string; filename: string }> = {
      'app.py': {
        content: HF_SPACES_APP_PY,
        contentType: 'text/x-python; charset=utf-8',
        filename: 'app.py',
      },
      Dockerfile: {
        content: HF_SPACES_DOCKERFILE,
        contentType: 'text/plain; charset=utf-8',
        filename: 'Dockerfile',
      },
      'requirements.txt': {
        content: HF_SPACES_REQUIREMENTS,
        contentType: 'text/plain; charset=utf-8',
        filename: 'requirements.txt',
      },
    };
    const match = files[file];
    if (!match) {
      res.status(404).json({ error: 'Không tìm thấy tệp mẫu triển khai Hugging Face Spaces.' });
      return;
    }
    res.setHeader('Content-Type', match.contentType);
    res.setHeader('Content-Disposition', `attachment; filename="${match.filename}"`);
    res.send(match.content);
  });

  app.post('/api/check-custom-endpoint', async (req, res) => {
    const rawUrl = typeof req.body?.customEndpoint === 'string' ? req.body.customEndpoint : '';
    const checked = validateCustomEndpointUrl(rawUrl);
    if (!checked.valid || !checked.normalized) {
      res.status(400).json({ ok: false, error: checked.error || 'URL API không hợp lệ.' });
      return;
    }

    const parsed = new URL(checked.normalized);
    const isGradio = isGradioSpaceUrl(checked.normalized);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15_000);

    try {
      if (isGradio) {
        const infoRes = await fetch(`${parsed.origin}/gradio_api/info`, {
          method: 'GET',
          signal: controller.signal,
        });
        if (infoRes.ok) {
          const info = (await infoRes.json().catch(() => ({}))) as {
            named_endpoints?: Record<string, unknown>;
          };
          const hasPredict = Boolean(info?.named_endpoints && info.named_endpoints['/predict']);
          const hasCpuFallback = Boolean(
            info?.named_endpoints && info.named_endpoints['/predict_cpu']
          );
          res.json({
            ok: true,
            status: 'ready',
            device:
              hasPredict && hasCpuFallback
                ? 'ZeroGPU + CPU dự phòng (không giới hạn lượt)'
                : hasPredict
                  ? 'ZeroGPU (Gradio API /predict)'
                  : 'ZeroGPU (Gradio Space)',
            predictUrl: parsed.origin,
          });
          return;
        }
        res.status(502).json({
          ok: false,
          predictUrl: parsed.origin,
          error: `Hugging Face Space phản hồi HTTP ${infoRes.status}. Nếu Space đang khởi động hoặc đang nạp mô hình, hãy đợi 1–2 phút rồi thử lại.`,
        });
        return;
      }

      const healthUrl = deriveCustomHealthUrl(checked.normalized);
      if (!healthUrl) {
        res.status(400).json({ ok: false, error: 'Không thể xác định địa chỉ /health từ URL đã nhập.' });
        return;
      }

      const upstream = await fetch(healthUrl, {
        method: 'GET',
        headers: {
          'ngrok-skip-browser-warning': 'true',
        },
        signal: controller.signal,
      });
      if (!upstream.ok) {
        res.status(502).json({
          ok: false,
          predictUrl: checked.normalized,
          error: `Máy chủ phản hồi HTTP ${upstream.status}. Nếu máy chủ đang khởi động, hãy đợi thêm 1–2 phút.`,
        });
        return;
      }
      const data = (await upstream.json().catch(() => ({}))) as Record<string, unknown>;
      const status = typeof data.status === 'string' ? data.status : 'ready';
      res.json({
        ok: true,
        status,
        device: typeof data.device === 'string' ? data.device : undefined,
        errorDetail: typeof data.error === 'string' ? data.error : undefined,
        predictUrl: checked.normalized,
      });
    } catch (err) {
      const msg =
        err instanceof Error && err.name === 'AbortError'
          ? 'Quá thời gian chờ phản hồi từ máy chủ (15 giây). Space có thể đang ngủ hoặc đang khởi động.'
          : 'Không thể kết nối tới địa chỉ đã nhập. Hãy kiểm tra Space đã ở trạng thái Running (Public) hay chưa.';
      res.status(502).json({ ok: false, predictUrl: isGradio ? parsed.origin : checked.normalized, error: msg });
    } finally {
      clearTimeout(timeoutId);
    }
  });

  app.post('/api/caption', upload.single('image'), async (req, res) => {
    try {
      let imageBuffer: Buffer | null = null;
      let mimeType = 'image/jpeg';
      let fileName = 'upload.jpg';

      if (req.file) {
        imageBuffer = req.file.buffer;
        mimeType = req.file.mimetype || 'image/jpeg';
        fileName = req.file.originalname || 'upload.jpg';
      } else if (req.body && typeof req.body.imageBase64 === 'string') {
        const stripped = stripDataUrlPrefix(req.body.imageBase64);
        mimeType =
          typeof req.body.mimeType === 'string' && req.body.mimeType
            ? req.body.mimeType.toLowerCase()
            : stripped.mimeType;
        imageBuffer = Buffer.from(stripped.base64, 'base64');
        fileName = typeof req.body.fileName === 'string' ? req.body.fileName : 'upload.jpg';
      }

      if (!imageBuffer || imageBuffer.length === 0) {
        res.status(400).json({
          error: 'Thiếu dữ liệu hình ảnh. Vui lòng gửi tệp qua trường "image" hoặc "imageBase64".',
        });
        return;
      }

      if (imageBuffer.length > MAX_IMAGE_SIZE_BYTES) {
        res.status(413).json({
          error: 'Dung lượng ảnh vượt quá giới hạn tối đa 10 MB.',
        });
        return;
      }

      if (!ALLOWED_IMAGE_MIME_TYPES.has(mimeType.toLowerCase())) {
        res.status(400).json({
          error: `Định dạng ảnh "${mimeType}" không được hỗ trợ. Hỗ trợ: JPG, PNG, WEBP, GIF.`,
        });
        return;
      }

      const rawStyle = req.body?.style;
      const style: CaptionStyle =
        rawStyle === 'detailed' || rawStyle === 'concise' || rawStyle === 'natural'
          ? rawStyle
          : 'natural';

      const customEndpoint =
        (typeof req.body?.customEndpoint === 'string' && req.body.customEndpoint.trim()) ||
        process.env.CUSTOM_CHECKPOINT_ENDPOINT ||
        DEFAULT_CUSTOM_ENDPOINT;

      const result = await generateWithCustomEndpoint(
        customEndpoint,
        imageBuffer,
        mimeType,
        fileName,
        style
      );
      res.json(result);
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : 'Đã xảy ra lỗi không xác định khi sinh mô tả ảnh.';
      const status =
        message.includes('URL') || message.includes('không hợp lệ') ? 400 : 500;
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distPath, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`ViMM-Cap server listening on http://0.0.0.0:${PORT}`);
  });
  // Giữ kết nối mở đủ lâu cho các lượt suy luận CPU dự phòng trên Hugging Face Spaces
  server.requestTimeout = 300_000;
  server.headersTimeout = 65_000;
  server.keepAliveTimeout = 65_000;
}

startServer().catch((err) => {
  console.error('Failed to start ViMM-Cap server:', err);
  process.exit(1);
});
