import { Upload } from 'lucide-react';
import type { ActiveTab } from '../types/caption';

interface TopNavProps {
  activeTab: ActiveTab;
  historyCount: number;
  onSelectTab: (tab: ActiveTab) => void;
  onTriggerUpload: () => void;
}

const NAV_ITEMS: { id: ActiveTab; label: string }[] = [
  { id: 'studio', label: 'Studio mô tả' },
  { id: 'history', label: 'Lịch sử' },
];

export function TopNav({
  activeTab,
  historyCount,
  onSelectTab,
  onTriggerUpload,
}: TopNavProps) {
  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-neutral-200">
      <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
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

        {/* Zone 3: Single Primary Action */}
        <div className="shrink-0">
          <button
            type="button"
            onClick={onTriggerUpload}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-4 h-4" aria-hidden="true" />
            <span>Tải ảnh lên</span>
          </button>
        </div>
      </div>

      {/* Compact single-row mobile navigation (keeps total sticky height <= 104px, well under 15% of 844px) */}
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
