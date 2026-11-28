import { Accessibility, Upload, X } from 'lucide-react';
import type { AccessibilityPreferences, ActiveTab } from '../types/caption';
import { countActiveAccessibilityModes } from '../utils/accessibilityUtils';

interface TopNavProps {
  activeTab: ActiveTab;
  historyCount: number;
  a11yPrefs: AccessibilityPreferences;
  a11yPanelOpen: boolean;
  onSelectTab: (tab: ActiveTab) => void;
  onTriggerUpload: () => void;
  onToggleA11yPanel: () => void;
  onUpdateA11yPref: <K extends keyof AccessibilityPreferences>(
    key: K,
    value: AccessibilityPreferences[K]
  ) => void;
  onResetA11yPrefs: () => void;
}

const NAV_ITEMS: { id: ActiveTab; label: string }[] = [
  { id: 'studio', label: 'Studio mô tả' },
  { id: 'history', label: 'Lịch sử' },
];

const A11Y_OPTIONS: {
  key: keyof AccessibilityPreferences;
  label: string;
  description: string;
}[] = [
  {
    key: 'autoRead',
    label: 'Tự động đọc mô tả',
    description: 'Tự động phát giọng tiếng Việt ngay khi sinh xong mô tả ảnh',
  },
  {
    key: 'largeText',
    label: 'Chữ lớn (Thị lực kém)',
    description: 'Tăng kích thước chữ và khoảng cách dòng dễ quan sát hơn',
  },
  {
    key: 'highContrast',
    label: 'Độ tương phản cao',
    description: 'Tăng độ sắc nét chữ, đường viền và khung tiêu điểm bàn phím',
  },
];

export function TopNav({
  activeTab,
  historyCount,
  a11yPrefs,
  a11yPanelOpen,
  onSelectTab,
  onTriggerUpload,
  onToggleA11yPanel,
  onUpdateA11yPref,
  onResetA11yPrefs,
}: TopNavProps) {
  const activeCount = countActiveAccessibilityModes(a11yPrefs);

  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-neutral-200">
      {/* WCAG Skip Link for Screen Reader & Keyboard Users */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-4 focus:py-2 focus:rounded-lg focus:bg-[#1D4ED8] focus:text-white focus:text-sm focus:font-semibold focus:shadow-lg"
      >
        Bỏ qua điều hướng đến nội dung chính
      </a>

      <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4 sm:gap-8">
        {/* Zone 1: Single-line Brand Wordmark */}
        <button
          type="button"
          onClick={() => onSelectTab('studio')}
          className="inline-flex items-center gap-2.5 text-lg font-bold tracking-tight text-[#111318] hover:text-[#1D4ED8] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <img
            src="/favicon.svg"
            alt=""
            aria-hidden="true"
            className="w-7 h-7 rounded-lg shrink-0"
          />
          <span>ViMM-Cap</span>
        </button>

        {/* Zone 2: Clean Single-Line Navigation Links */}
        <nav
          aria-label="Điều hướng chính"
          className="hidden md:flex items-center gap-7"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`relative py-2 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? 'text-[#111318]'
                    : 'text-neutral-500 hover:text-[#111318]'
                }`}
              >
                <span>
                  {item.label}
                  {item.id === 'history' && historyCount > 0 ? (
                    <span className="ml-1.5 text-xs text-neutral-400 tabular-nums">
                      ({historyCount})
                    </span>
                  ) : null}
                </span>
                {isActive ? (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 -bottom-[15px] h-[2px] bg-[#1D4ED8]"
                  />
                ) : null}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Accessibility Toggle + Primary Action */}
        <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onToggleA11yPanel}
            aria-expanded={a11yPanelOpen}
            aria-controls="a11y-panel"
            aria-label="Mở cài đặt trợ năng cho người khiếm thị (Alt + A)"
            className={`inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              a11yPanelOpen || activeCount > 0
                ? 'border-[#1D4ED8] text-[#1D4ED8] bg-[#1D4ED8]/[0.06]'
                : 'border-neutral-200 text-neutral-700 bg-white hover:bg-neutral-50'
            }`}
          >
            <Accessibility className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span className="hidden sm:inline">
              Trợ năng{activeCount > 0 ? ` (${activeCount})` : ''}
            </span>
          </button>

          <button
            type="button"
            onClick={onTriggerUpload}
            className="inline-flex items-center gap-2 px-3.5 sm:px-4 py-2 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-4 h-4" aria-hidden="true" />
            <span>Tải ảnh lên</span>
          </button>
        </div>
      </div>

      {/* Accessibility Disclosure Panel */}
      {a11yPanelOpen ? (
        <section
          id="a11y-panel"
          aria-label="Cài đặt trợ năng cho người khiếm thị"
          className="border-t border-neutral-200 bg-[#FAFAFA]"
        >
          <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-4 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <div className="space-y-0.5">
                <h2 className="text-sm font-semibold text-[#111318]">
                  Chế độ trợ năng cho người khiếm thị & thị lực kém
                </h2>
                <p className="text-xs text-neutral-600">
                  Cài đặt được lưu tự động trên trình duyệt và tương thích với trình đọc màn hình (NVDA, VoiceOver, TalkBack).
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                {activeCount > 0 ? (
                  <button
                    type="button"
                    onClick={onResetA11yPrefs}
                    className="px-2.5 py-1.5 text-xs font-medium text-neutral-700 hover:text-[#111318] border border-neutral-300 bg-white rounded-lg cursor-pointer"
                  >
                    Đặt lại mặc định
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={onToggleA11yPanel}
                  aria-label="Đóng bảng trợ năng"
                  className="inline-flex items-center justify-center w-8 h-8 rounded-lg text-neutral-600 hover:text-[#111318] hover:bg-neutral-200/70 cursor-pointer"
                >
                  <X className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {A11Y_OPTIONS.map((opt) => {
                const checked = a11yPrefs[opt.key];
                return (
                  <button
                    key={opt.key}
                    type="button"
                    role="switch"
                    aria-checked={checked}
                    onClick={() => onUpdateA11yPref(opt.key, !checked)}
                    className={`text-left p-3.5 rounded-xl border bg-white flex items-start justify-between gap-3 transition-colors cursor-pointer ${
                      checked
                        ? 'border-[#1D4ED8] ring-1 ring-[#1D4ED8]/25'
                        : 'border-neutral-200 hover:border-neutral-400'
                    }`}
                  >
                    <span className="space-y-1">
                      <span className="block text-sm font-semibold text-[#111318]">
                        {opt.label}
                      </span>
                      <span className="block text-xs text-neutral-600 leading-relaxed">
                        {opt.description}
                      </span>
                    </span>
                    <span
                      aria-hidden="true"
                      className={`mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition-colors ${
                        checked ? 'bg-[#1D4ED8] justify-end' : 'bg-neutral-300 justify-start'
                      }`}
                    >
                      <span className="h-4 w-4 rounded-full bg-white shadow-xs" />
                    </span>
                  </button>
                );
              })}
            </div>

            <p className="text-xs text-neutral-600 flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="font-semibold text-[#111318]">Phím tắt bàn phím:</span>
              <span>
                <kbd className="font-mono px-1.5 py-0.5 bg-white border border-neutral-300 rounded text-[11px]">
                  Alt + U
                </kbd>{' '}
                Tải ảnh
              </span>
              <span>
                <kbd className="font-mono px-1.5 py-0.5 bg-white border border-neutral-300 rounded text-[11px]">
                  Alt + G
                </kbd>{' '}
                Sinh mô tả
              </span>
              <span>
                <kbd className="font-mono px-1.5 py-0.5 bg-white border border-neutral-300 rounded text-[11px]">
                  Alt + R
                </kbd>{' '}
                Nghe / Dừng đọc
              </span>
              <span>
                <kbd className="font-mono px-1.5 py-0.5 bg-white border border-neutral-300 rounded text-[11px]">
                  Esc
                </kbd>{' '}
                Dừng đọc
              </span>
              <span>
                <kbd className="font-mono px-1.5 py-0.5 bg-white border border-neutral-300 rounded text-[11px]">
                  Alt + A
                </kbd>{' '}
                Mở / đóng trợ năng
              </span>
            </p>
          </div>
        </section>
      ) : null}

      {/* Compact single-row mobile navigation */}
      <nav
        aria-label="Điều hướng di động"
        className="md:hidden border-t border-neutral-100 px-4 flex items-center gap-5 overflow-x-auto h-10"
      >
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`text-xs font-medium whitespace-nowrap shrink-0 py-1.5 border-b-2 transition-colors cursor-pointer ${
                isActive
                  ? 'text-[#111318] border-[#1D4ED8]'
                  : 'text-neutral-500 border-transparent hover:text-[#111318]'
              }`}
            >
              {item.label}
              {item.id === 'history' && historyCount > 0 ? ` (${historyCount})` : ''}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
