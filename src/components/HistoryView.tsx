import { useMemo, useState } from 'react';
import { Check, Copy, Image as ImageIcon, Search, Trash2 } from 'lucide-react';
import type { CaptionStyle, HistoryItem } from '../types/caption';
import {
  STYLE_LABELS,
  copyTextToClipboard,
  filterHistoryItems,
  formatDuration,
} from '../utils/captionUtils';

interface HistoryViewProps {
  items: HistoryItem[];
  onOpenInStudio: (item: HistoryItem) => void;
  onDeleteItem: (id: string) => void;
  onClearAll: () => void;
  onGoToStudio: () => void;
}

const FILTER_OPTIONS: { value: CaptionStyle | 'all'; label: string }[] = [
  { value: 'all', label: 'Tất cả' },
  { value: 'natural', label: 'Tự nhiên' },
  { value: 'detailed', label: 'Chi tiết' },
  { value: 'concise', label: 'Ngắn gọn' },
];

export function HistoryView({
  items,
  onOpenInStudio,
  onDeleteItem,
  onClearAll,
  onGoToStudio,
}: HistoryViewProps) {
  const [query, setQuery] = useState('');
  const [styleFilter, setStyleFilter] = useState<CaptionStyle | 'all'>('all');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [brokenImages, setBrokenImages] = useState<Record<string, boolean>>({});

  const filtered = useMemo(
    () => filterHistoryItems(items, query, styleFilter),
    [items, query, styleFilter]
  );

  const handleCopy = async (item: HistoryItem) => {
    const ok = await copyTextToClipboard(item.caption);
    if (ok) {
      setCopiedId(item.id);
      window.setTimeout(() => {
        setCopiedId((curr) => (curr === item.id ? null : curr));
      }, 1800);
    }
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#111318]">
            Lịch sử mô tả ảnh
          </h1>
          <p className="text-sm text-neutral-600">
            Các câu mô tả được lưu tự động trên trình duyệt để bạn dễ dàng tra cứu, so sánh và tái sử dụng.
          </p>
        </div>

        {items.length > 0 ? (
          <button
            type="button"
            onClick={onClearAll}
            className="self-start sm:self-auto px-3.5 py-2 text-xs font-medium text-red-700 hover:bg-red-50 border border-neutral-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Xóa toàn bộ lịch sử
          </button>
        ) : null}
      </div>

      {/* Search & Filter Toolbar */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-4">
        <div className="relative flex-1 max-w-md">
          <Search
            className="w-4 h-4 text-neutral-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <label htmlFor="history-search" className="sr-only">
            Tìm kiếm theo mô tả, chủ thể hoặc tên tệp ảnh
          </label>
          <input
            id="history-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Tìm theo từ khóa, mô tả hoặc tên tệp..."
            className="w-full pl-10 pr-4 py-2.5 text-sm bg-white border border-neutral-200 rounded-xl text-[#111318] placeholder:text-neutral-400"
          />
        </div>

        <div
          role="group"
          aria-label="Lọc lịch sử theo phong cách mô tả"
          className="inline-flex items-center gap-1 p-1 bg-neutral-100 rounded-xl self-start sm:self-auto overflow-x-auto"
        >
          {FILTER_OPTIONS.map((opt) => {
            const active = styleFilter === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => setStyleFilter(opt.value)}
                aria-pressed={active}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-white text-[#111318] shadow-xs'
                    : 'text-neutral-600 hover:text-[#111318]'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Populated vs Empty States */}
      {items.length === 0 ? (
        <div className="bg-white border border-neutral-200 rounded-2xl px-6 py-16 text-center space-y-4">
          <div className="w-12 h-12 mx-auto rounded-xl bg-neutral-100 flex items-center justify-center text-neutral-500">
            <ImageIcon className="w-5 h-5" aria-hidden="true" />
          </div>
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-[#111318]">
              Chưa có bản ghi mô tả nào
            </h2>
            <p className="text-sm text-neutral-500 max-w-md mx-auto">
              Hãy tải ảnh lên hoặc chọn một ảnh mẫu trong Studio để sinh câu mô tả tiếng Việt đầu tiên.
            </p>
          </div>
          <button
            type="button"
            onClick={onGoToStudio}
            className="inline-flex items-center px-4 py-2.5 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors cursor-pointer"
          >
            Mở Studio mô tả
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="bg-white border border-neutral-200 rounded-2xl px-6 py-12 text-center space-y-2">
          <p className="text-sm font-medium text-[#111318]">
            Không tìm thấy kết quả phù hợp với bộ lọc hiện tại
          </p>
          <button
            type="button"
            onClick={() => {
              setQuery('');
              setStyleFilter('all');
            }}
            className="text-xs font-medium text-[#1D4ED8] hover:underline cursor-pointer"
          >
            Đặt lại tìm kiếm và bộ lọc
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6" data-testid="history-list">
          {filtered.map((item) => {
            const dateStr = new Date(item.createdAt).toLocaleString('vi-VN', {
              hour: '2-digit',
              minute: '2-digit',
              day: '2-digit',
              month: '2-digit',
            });
            return (
              <article
                key={item.id}
                className="bg-white border border-neutral-200 rounded-2xl overflow-hidden flex flex-col justify-between"
              >
                <div>
                  <button
                    type="button"
                    onClick={() => onOpenInStudio(item)}
                    className="block w-full aspect-[4/3] bg-neutral-100 overflow-hidden cursor-pointer"
                    aria-label={`Mở lại ảnh ${item.imageName} trong Studio`}
                  >
                    {brokenImages[item.id] ? (
                      <div className="w-full h-full flex items-center justify-center text-xs text-neutral-400">
                        {item.imageName}
                      </div>
                    ) : (
                      <img
                        src={item.thumbnailSrc}
                        alt={item.caption}
                        referrerPolicy="no-referrer"
                        onError={() =>
                          setBrokenImages((prev) => ({ ...prev, [item.id]: true }))
                        }
                        className="w-full h-full object-cover hover:scale-[1.02] transition-transform duration-200"
                      />
                    )}
                  </button>

                  <div className="p-5 space-y-3">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-neutral-500 tabular-nums">
                      <span className="font-medium text-neutral-700 truncate max-w-[140px]">
                        {item.imageName}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{STYLE_LABELS[item.style].label}</span>
                      <span aria-hidden="true">·</span>
                      <span>{dateStr}</span>
                    </div>

                    <p className="text-sm text-[#111318] leading-relaxed line-clamp-4">
                      {item.caption}
                    </p>
                  </div>
                </div>

                <div className="px-5 py-3 border-t border-neutral-100 flex items-center justify-between gap-2 text-xs">
                  <span className="text-neutral-400 tabular-nums">
                    {formatDuration(item.processingMs)}
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => handleCopy(item)}
                      aria-label={`Sao chép mô tả của ${item.imageName}`}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-neutral-600 hover:text-[#111318] hover:bg-neutral-100 rounded-lg transition-colors cursor-pointer"
                    >
                      {copiedId === item.id ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                          <span className="text-emerald-700">Đã chép</span>
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Sao chép</span>
                        </>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteItem(item.id)}
                      aria-label={`Xóa bản ghi ${item.imageName}`}
                      className="inline-flex items-center justify-center w-8 h-8 text-neutral-500 hover:text-red-600 hover:bg-red-50 rounded-lg transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
