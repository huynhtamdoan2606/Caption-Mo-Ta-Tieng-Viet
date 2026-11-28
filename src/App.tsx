import { useCallback, useEffect, useRef, useState } from 'react';
import { TopNav } from './components/TopNav';
import { CaptionStudio } from './components/CaptionStudio';
import { HistoryView } from './components/HistoryView';
import { ApiDocsView } from './components/ApiDocsView';
import { ModelArchitectureView } from './components/ModelArchitectureView';
import { ImageLightbox } from './components/ImageLightbox';
import type {
  AccessibilityPreferences,
  ActiveTab,
  CaptionResult,
  CaptionStyle,
  HistoryItem,
  SampleImage,
  SelectedImage,
} from './types/caption';
import {
  ACCESSIBILITY_STORAGE_KEY,
  DEFAULT_ACCESSIBILITY_PREFS,
  buildScreenReaderAnnouncement,
  parseAccessibilityPrefs,
  resolveShortcutAction,
} from './utils/accessibilityUtils';
import {
  parseApiJsonResponse,
  parseCaptionResponse,
  resolveCustomEndpoint,
  resolveTabFromSearch,
  validateCustomEndpointUrl,
  validateImageFile,
} from './utils/captionUtils';

const HISTORY_STORAGE_KEY = 'vietcaption_history_v1';
const CUSTOM_ENDPOINT_STORAGE_KEY = 'vietcaption_custom_endpoint_v1';
const MAX_HISTORY_ITEMS = 30;

function loadA11yPrefsFromStorage(): AccessibilityPreferences {
  try {
    return parseAccessibilityPrefs(window.localStorage.getItem(ACCESSIBILITY_STORAGE_KEY));
  } catch {
    return { ...DEFAULT_ACCESSIBILITY_PREFS };
  }
}

function loadCustomEndpointFromStorage(): string {
  try {
    return resolveCustomEndpoint(window.localStorage.getItem(CUSTOM_ENDPOINT_STORAGE_KEY));
  } catch {
    return resolveCustomEndpoint(null);
  }
}

function loadInitialTab(): ActiveTab {
  try {
    return resolveTabFromSearch(window.location.search);
  } catch {
    return 'studio';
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
  const [activeTab, setActiveTab] = useState<ActiveTab>(() => loadInitialTab());
  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [style, setStyle] = useState<CaptionStyle>('natural');
  const [customEndpoint, setCustomEndpoint] = useState<string>(() =>
    loadCustomEndpointFromStorage()
  );
  const [isGenerating, setIsGenerating] = useState(false);
  const [result, setResult] = useState<CaptionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>(() => loadHistoryFromStorage());
  const [a11yPrefs, setA11yPrefs] = useState<AccessibilityPreferences>(() =>
    loadA11yPrefsFromStorage()
  );
  const [a11yPanelOpen, setA11yPanelOpen] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const [latestGeneratedAt, setLatestGeneratedAt] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const speechCommandRef = useRef<{ toggle: () => void; stop: () => void } | null>(null);

  const announce = useCallback((message: string) => {
    // Clear then set so repeated announcements still trigger screen readers
    setAnnouncement('');
    window.setTimeout(() => setAnnouncement(message), 30);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('a11y-large-text', a11yPrefs.largeText);
    root.classList.toggle('a11y-high-contrast', a11yPrefs.highContrast);
    try {
      window.localStorage.setItem(ACCESSIBILITY_STORAGE_KEY, JSON.stringify(a11yPrefs));
    } catch {
      // Ignore storage errors
    }
  }, [a11yPrefs]);

  const handleUpdateA11yPref = useCallback(
    <K extends keyof AccessibilityPreferences>(key: K, value: AccessibilityPreferences[K]) => {
      setA11yPrefs((prev) => ({ ...prev, [key]: value }));
      const labels: Record<keyof AccessibilityPreferences, string> = {
        autoRead: 'Tự động đọc mô tả',
        largeText: 'Chế độ chữ lớn',
        highContrast: 'Chế độ tương phản cao',
      };
      announce(
        buildScreenReaderAnnouncement({
          type: 'pref_changed',
          label: labels[key],
          enabled: Boolean(value),
        })
      );
    },
    [announce]
  );

  const handleResetA11yPrefs = useCallback(() => {
    setA11yPrefs({ ...DEFAULT_ACCESSIBILITY_PREFS });
    announce('Đã đặt lại tất cả tùy chọn trợ năng về mặc định.');
  }, [announce]);

  useEffect(() => {
    const handlePopState = () => {
      setActiveTab(resolveTabFromSearch(window.location.search));
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const handleSelectTab = useCallback((tab: ActiveTab) => {
    setActiveTab(tab);
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.has('view')) {
        url.searchParams.delete('view');
        window.history.replaceState({}, '', url.pathname + url.search + url.hash);
      }
    } catch {
      // Ignore history API errors
    }
  }, []);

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
      announce(buildScreenReaderAnnouncement({ type: 'image_selected', name: file.name }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Không thể tải tệp ảnh vừa chọn.';
      setError(msg);
      announce(buildScreenReaderAnnouncement({ type: 'error', message: msg }));
    }
  }, [announce]);

  const handleSelectSample = useCallback(
    async (sample: SampleImage) => {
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
      announce(buildScreenReaderAnnouncement({ type: 'image_selected', name: sample.title }));
    },
    [announce]
  );

  const handleClearImage = useCallback(() => {
    setSelectedImage(null);
    setSelectedFile(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    if (cameraInputRef.current) {
      cameraInputRef.current.value = '';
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

    const urlValidation = validateCustomEndpointUrl(customEndpoint);
    if (!urlValidation.valid) {
      setError(urlValidation.error || 'URL API checkpoint chưa hợp lệ.');
      return;
    }

    setIsGenerating(true);
    setError(null);
    announce(buildScreenReaderAnnouncement({ type: 'generating' }));

    try {
      let imagePayload: Blob;
      let imageFileName: string;
      if (selectedFile) {
        imagePayload = selectedFile;
        imageFileName = selectedFile.name;
      } else {
        const res = await fetch(selectedImage.src);
        if (!res.ok) {
          throw new Error('Không thể đọc dữ liệu ảnh đã chọn để gửi lên máy chủ.');
        }
        imagePayload = await res.blob();
        imageFileName = selectedImage.name;
      }

      let rawJson: unknown = null;
      let lastFetchError: string | null = null;

      for (let attempt = 0; attempt < 2; attempt++) {
        if (attempt > 0) {
          await new Promise((resolve) => window.setTimeout(resolve, 1500));
        }
        const formData = new FormData();
        formData.append('image', imagePayload, imageFileName);
        formData.append('style', style);
        formData.append('engine', 'custom');
        formData.append('customEndpoint', customEndpoint.trim());

        let response: Response;
        try {
          response = await fetch('/api/caption', {
            method: 'POST',
            body: formData,
          });
        } catch {
          lastFetchError =
            'Mất kết nối mạng tới máy chủ web. Vui lòng kiểm tra kết nối rồi thử lại.';
          if (attempt === 0) continue;
          throw new Error(lastFetchError);
        }

        const responseText = await response.text().catch(() => '');
        const checkedResponse = parseApiJsonResponse(
          response.status,
          response.headers.get('content-type'),
          responseText
        );

        if (checkedResponse.ok) {
          rawJson = checkedResponse.data;
          lastFetchError = null;
          break;
        }

        lastFetchError = checkedResponse.error;
        if (!checkedResponse.retryable || attempt > 0) {
          throw new Error(checkedResponse.error);
        }
      }

      if (rawJson === null) {
        throw new Error(
          lastFetchError || 'Không nhận được phản hồi hợp lệ từ máy chủ. Vui lòng thử lại.'
        );
      }

      const parsed = parseCaptionResponse(rawJson, style);
      setResult(parsed);
      setLatestGeneratedAt(parsed.createdAt);
      announce(buildScreenReaderAnnouncement({ type: 'caption_ready', caption: parsed.caption }));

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
      const msg =
        err instanceof Error
          ? err.message
          : 'Không thể sinh mô tả ảnh lúc này. Vui lòng thử lại.';
      setError(msg);
      announce(buildScreenReaderAnnouncement({ type: 'error', message: msg }));
    } finally {
      setIsGenerating(false);
    }
  }, [selectedImage, selectedFile, style, customEndpoint, announce]);

  // Global accessibility keyboard shortcuts (Alt+U, Alt+G, Alt+R, Alt+A, Escape)
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const action = resolveShortcutAction({
        key: event.key,
        altKey: event.altKey,
        ctrlKey: event.ctrlKey,
        metaKey: event.metaKey,
        targetTagName: target?.tagName,
        isContentEditable: target?.isContentEditable,
      });
      if (!action) return;

      if (action === 'stop_speech') {
        speechCommandRef.current?.stop();
        if (a11yPanelOpen) {
          setA11yPanelOpen(false);
        }
        return;
      }

      event.preventDefault();
      if (action === 'upload') {
        handleTriggerUpload();
      } else if (action === 'generate') {
        if (activeTab !== 'studio') {
          handleSelectTab('studio');
        }
        if (selectedImage && !isGenerating) {
          void handleGenerate();
        } else if (!selectedImage) {
          announce('Chưa có ảnh được chọn. Nhấn Alt cộng U để tải ảnh lên.');
        }
      } else if (action === 'toggle_speech') {
        speechCommandRef.current?.toggle();
      } else if (action === 'toggle_a11y') {
        setA11yPanelOpen((prev) => !prev);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    a11yPanelOpen,
    activeTab,
    announce,
    handleGenerate,
    handleSelectTab,
    handleTriggerUpload,
    isGenerating,
    selectedImage,
  ]);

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
      {/* Screen-reader live announcement region (NVDA / VoiceOver / TalkBack) */}
      <div
        role="status"
        aria-live="assertive"
        aria-atomic="true"
        className="sr-only"
      >
        {announcement}
      </div>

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

      {/* Hidden direct camera input for mobile/laptop capture */}
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        aria-label="Chụp ảnh trực tiếp từ camera"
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
        a11yPrefs={a11yPrefs}
        a11yPanelOpen={a11yPanelOpen}
        onSelectTab={handleSelectTab}
        onTriggerUpload={handleTriggerUpload}
        onToggleA11yPanel={() => setA11yPanelOpen((prev) => !prev)}
        onUpdateA11yPref={handleUpdateA11yPref}
        onResetA11yPrefs={handleResetA11yPrefs}
      />

      <main
        id="main-content"
        tabIndex={-1}
        className="flex-1 max-w-[1360px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-7 outline-none"
      >
        {activeTab === 'studio' ? (
          <CaptionStudio
            selectedImage={selectedImage}
            style={style}
            customEndpoint={customEndpoint}
            isGenerating={isGenerating}
            result={result}
            error={error}
            autoReadEnabled={a11yPrefs.autoRead}
            latestGeneratedAt={latestGeneratedAt}
            onSelectFile={handleSelectFile}
            onSelectSample={handleSelectSample}
            onClearImage={handleClearImage}
            onChangeStyle={setStyle}
            onChangeCustomEndpoint={setCustomEndpoint}
            onGenerate={handleGenerate}
            onOpenLightbox={() => setLightboxOpen(true)}
            fileInputRef={fileInputRef}
            cameraInputRef={cameraInputRef}
            speechCommandRef={speechCommandRef}
          />
        ) : null}

        {activeTab === 'history' ? (
          <HistoryView
            items={history}
            onOpenInStudio={handleOpenHistoryItem}
            onDeleteItem={handleDeleteHistoryItem}
            onClearAll={handleClearHistory}
            onGoToStudio={() => handleSelectTab('studio')}
          />
        ) : null}

        {activeTab === 'api' ? <ApiDocsView /> : null}

        {activeTab === 'architecture' ? <ModelArchitectureView /> : null}
      </main>

      <footer className="border-t border-neutral-200 bg-white mt-12">
        <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-neutral-500">
          <p>
            ViMM-Cap — Hệ thống sinh mô tả ảnh tiếng Việt dựa trên kiến trúc học sâu đa phương thức
          </p>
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
