import { useCallback, useEffect, useRef, useState } from 'react';
import { TopNav } from './components/TopNav';
import { CaptionStudio } from './components/CaptionStudio';
import { HistoryView } from './components/HistoryView';
import { ApiDocsView } from './components/ApiDocsView';
import { ModelArchitectureView } from './components/ModelArchitectureView';
import { ImageLightbox } from './components/ImageLightbox';
import type {
  ActiveTab,
  CaptionResult,
  CaptionStyle,
  HistoryItem,
  InferenceEngine,
  SampleImage,
  SelectedImage,
} from './types/caption';
import {
  parseCaptionResponse,
  validateCustomEndpointUrl,
  validateImageFile,
} from './utils/captionUtils';

const HISTORY_STORAGE_KEY = 'vietcaption_history_v1';
const CUSTOM_ENDPOINT_STORAGE_KEY = 'vietcaption_custom_endpoint_v1';
const MAX_HISTORY_ITEMS = 30;

function loadCustomEndpointFromStorage(): string {
  try {
    return window.localStorage.getItem(CUSTOM_ENDPOINT_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

function loadHistoryFromStorage(): HistoryItem[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Không thể đọc tệp ảnh từ thiết bị.'));
    reader.readAsDataURL(file);
  });
}

function measureImageDimensions(src: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = src;
  });
}

async function createThumbnailDataUrl(src: string): Promise<string> {
  if (!src.startsWith('data:')) {
    return src;
  }
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const maxSide = 480;
      const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(img.width * scale));
      canvas.height = Math.max(1, Math.round(img.height * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        resolve(src);
        return;
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL('image/jpeg', 0.78));
    };
    img.onerror = () => resolve(src);
    img.src = src;
  });
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('studio');
  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [style, setStyle] = useState<CaptionStyle>('natural');
  const [engine, setEngine] = useState<InferenceEngine>('cloud');
  const [customEndpoint, setCustomEndpoint] = useState<string>(() =>
    loadCustomEndpointFromStorage()
  );
  const [isGenerating, setIsGenerating] = useState(false);
  const [result, setResult] = useState<CaptionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>(() => loadHistoryFromStorage());

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(CUSTOM_ENDPOINT_STORAGE_KEY, customEndpoint);
    } catch {
      // Ignore storage errors
    }
  }, [customEndpoint]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        HISTORY_STORAGE_KEY,
        JSON.stringify(history.slice(0, MAX_HISTORY_ITEMS))
      );
    } catch {
      // Ignore quota exceeded errors gracefully
    }
  }, [history]);

  const handleSelectFile = useCallback(async (file: File) => {
    const check = validateImageFile({
      name: file.name,
      type: file.type,
      size: file.size,
    });
    if (!check.valid) {
      setError(check.error);
      setActiveTab('studio');
      return;
    }

    setError(null);
    setResult(null);
    setActiveTab('studio');

    try {
      const dataUrl = await readFileAsDataUrl(file);
      const dims = await measureImageDimensions(dataUrl);
      setSelectedFile(file);
      setSelectedImage({
        id: `upload-${Date.now()}`,
        name: file.name,
        src: dataUrl,
        mimeType: file.type || 'image/jpeg',
        sizeBytes: file.size,
        width: dims.width || undefined,
        height: dims.height || undefined,
        isSample: false,
      });
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Không thể tải tệp ảnh vừa chọn.'
      );
    }
  }, []);

  const handleSelectSample = useCallback(async (sample: SampleImage) => {
    setError(null);
    setResult(null);
    setSelectedFile(null);
    setActiveTab('studio');

    const dims = await measureImageDimensions(sample.src);
    setSelectedImage({
      id: sample.id,
      name: sample.fileName,
      src: sample.src,
      mimeType: sample.mimeType,
      sizeBytes: 0,
      width: dims.width || undefined,
      height: dims.height || undefined,
      isSample: true,
      sampleLocation: sample.location,
    });
  }, []);

  const handleClearImage = useCallback(() => {
    setSelectedImage(null);
    setSelectedFile(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  }, []);

  const handleTriggerUpload = useCallback(() => {
    setActiveTab('studio');
    fileInputRef.current?.click();
  }, []);

  const handleGenerate = useCallback(async () => {
    if (!selectedImage) {
      setError('Vui lòng tải ảnh lên hoặc chọn ảnh mẫu trước khi sinh mô tả.');
      return;
    }

    if (engine === 'custom') {
      const urlValidation = validateCustomEndpointUrl(customEndpoint);
      if (!urlValidation.valid) {
        setError(urlValidation.error || 'URL API checkpoint chưa hợp lệ.');
        return;
      }
    }

    setIsGenerating(true);
    setError(null);

    try {
      const formData = new FormData();
      if (selectedFile) {
        formData.append('image', selectedFile, selectedFile.name);
      } else {
        const res = await fetch(selectedImage.src);
        if (!res.ok) {
          throw new Error('Không thể đọc dữ liệu ảnh đã chọn để gửi lên máy chủ.');
        }
        const blob = await res.blob();
        formData.append('image', blob, selectedImage.name);
      }
      formData.append('style', style);
      formData.append('engine', engine);
      if (engine === 'custom') {
        formData.append('customEndpoint', customEndpoint.trim());
      }

      const response = await fetch('/api/caption', {
        method: 'POST',
        body: formData,
      });

      const rawJson = await response.json().catch(() => ({}));
      if (!response.ok) {
        const message =
          typeof rawJson?.error === 'string'
            ? rawJson.error
            : `Máy chủ trả về lỗi HTTP ${response.status}.`;
        throw new Error(message);
      }

      const parsed = parseCaptionResponse(rawJson, style);
      setResult(parsed);

      const thumb = await createThumbnailDataUrl(selectedImage.src);
      const entry: HistoryItem = {
        id: `cap-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        imageName: selectedImage.name,
        thumbnailSrc: thumb,
        caption: parsed.caption,
        style: parsed.style,
        analysis: parsed.analysis,
        engineUsed: parsed.engineUsed,
        modelLabel: parsed.modelLabel,
        processingMs: parsed.processingMs,
        createdAt: parsed.createdAt,
      };
      setHistory((prev) => [entry, ...prev].slice(0, MAX_HISTORY_ITEMS));
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Không thể sinh mô tả ảnh lúc này. Vui lòng thử lại.'
      );
    } finally {
      setIsGenerating(false);
    }
  }, [selectedImage, selectedFile, style, engine, customEndpoint]);

  const handleOpenHistoryItem = useCallback(async (item: HistoryItem) => {
    const dims = await measureImageDimensions(item.thumbnailSrc);
    setSelectedFile(null);
    setSelectedImage({
      id: item.id,
      name: item.imageName,
      src: item.thumbnailSrc,
      mimeType: 'image/jpeg',
      sizeBytes: 0,
      width: dims.width || undefined,
      height: dims.height || undefined,
    });
    setStyle(item.style);
    setResult({
      caption: item.caption,
      style: item.style,
      analysis: item.analysis,
      engineUsed: item.engineUsed,
      modelLabel: item.modelLabel,
      processingMs: item.processingMs,
      createdAt: item.createdAt,
    });
    setError(null);
    setActiveTab('studio');
  }, []);

  const handleDeleteHistoryItem = useCallback((id: string) => {
    setHistory((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const handleClearHistory = useCallback(() => {
    setHistory([]);
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-[#FAFAFA] text-[#111318]">
      {/* Hidden global file input shared by TopNav CTA & Studio dropzone */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/gif"
        aria-label="Tải tệp ảnh từ thiết bị"
        className="sr-only"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) {
            handleSelectFile(file);
          }
          event.target.value = '';
        }}
      />

      <TopNav
        activeTab={activeTab}
        historyCount={history.length}
        onSelectTab={setActiveTab}
        onTriggerUpload={handleTriggerUpload}
      />

      <main className="flex-1 max-w-[1360px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-7">
        {activeTab === 'studio' ? (
          <CaptionStudio
            selectedImage={selectedImage}
            style={style}
            engine={engine}
            customEndpoint={customEndpoint}
            isGenerating={isGenerating}
            result={result}
            error={error}
            onSelectFile={handleSelectFile}
            onSelectSample={handleSelectSample}
            onClearImage={handleClearImage}
            onChangeStyle={setStyle}
            onChangeEngine={setEngine}
            onChangeCustomEndpoint={setCustomEndpoint}
            onGenerate={handleGenerate}
            onOpenLightbox={() => setLightboxOpen(true)}
            onOpenApiDocs={() => setActiveTab('api')}
            fileInputRef={fileInputRef}
          />
        ) : null}

        {activeTab === 'history' ? (
          <HistoryView
            items={history}
            onOpenInStudio={handleOpenHistoryItem}
            onDeleteItem={handleDeleteHistoryItem}
            onClearAll={handleClearHistory}
            onGoToStudio={() => setActiveTab('studio')}
          />
        ) : null}

        {activeTab === 'api' ? <ApiDocsView /> : null}

        {activeTab === 'architecture' ? <ModelArchitectureView /> : null}
      </main>

      <footer className="border-t border-neutral-200 bg-white mt-12">
        <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-neutral-500">
          <p>ViệtCaption — Hệ thống sinh mô tả ảnh tiếng Việt (Thị giác máy tính & NLP)</p>
          <div className="flex items-center gap-5">
            <button
              type="button"
              onClick={() => setActiveTab('api')}
              className="hover:text-[#111318] transition-colors cursor-pointer"
            >
              Tài liệu API
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('architecture')}
              className="hover:text-[#111318] transition-colors cursor-pointer"
            >
              Kiến trúc mô hình
            </button>
          </div>
        </div>
      </footer>

      {lightboxOpen && selectedImage ? (
        <ImageLightbox
          src={selectedImage.src}
          alt={selectedImage.name}
          title={selectedImage.name}
          caption={result?.caption}
          onClose={() => setLightboxOpen(false)}
        />
      ) : null}
    </div>
  );
}
