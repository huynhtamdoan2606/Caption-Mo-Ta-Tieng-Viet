import type { AccessibilityPreferences } from '../types/caption';

export const ACCESSIBILITY_STORAGE_KEY = 'vimmcap_a11y_v1';

export const DEFAULT_ACCESSIBILITY_PREFS: AccessibilityPreferences = {
  autoRead: false,
  highContrast: false,
  largeText: false,
};

export function parseAccessibilityPrefs(raw: string | null): AccessibilityPreferences {
  if (!raw) return { ...DEFAULT_ACCESSIBILITY_PREFS };
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') {
      return { ...DEFAULT_ACCESSIBILITY_PREFS };
    }
    const obj = parsed as Record<string, unknown>;
    return {
      autoRead: Boolean(obj.autoRead),
      highContrast: Boolean(obj.highContrast),
      largeText: Boolean(obj.largeText),
    };
  } catch {
    return { ...DEFAULT_ACCESSIBILITY_PREFS };
  }
}

export function countActiveAccessibilityModes(prefs: AccessibilityPreferences): number {
  let count = 0;
  if (prefs.autoRead) count += 1;
  if (prefs.highContrast) count += 1;
  if (prefs.largeText) count += 1;
  return count;
}

export type ShortcutAction =
  | 'upload'
  | 'generate'
  | 'toggle_speech'
  | 'stop_speech'
  | 'toggle_a11y';

export interface ShortcutEventLike {
  key: string;
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  targetTagName?: string;
  isContentEditable?: boolean;
}

export function resolveShortcutAction(event: ShortcutEventLike): ShortcutAction | null {
  const key = (event.key || '').toLowerCase();
  const tag = (event.targetTagName || '').toUpperCase();
  const inEditableField =
    tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(event.isContentEditable);

  if (key === 'escape') {
    return 'stop_speech';
  }

  // Only handle Alt+<key> shortcuts (never hijack Ctrl/Cmd browser combos)
  if (!event.altKey || event.ctrlKey || event.metaKey) {
    return null;
  }

  // Avoid hijacking typing in text fields except Alt+A to toggle accessibility panel
  if (inEditableField && key !== 'a') {
    return null;
  }

  if (key === 'u') return 'upload';
  if (key === 'g') return 'generate';
  if (key === 'r') return 'toggle_speech';
  if (key === 'a') return 'toggle_a11y';
  return null;
}

export type AnnouncementEvent =
  | { type: 'image_selected'; name: string }
  | { type: 'generating' }
  | { type: 'caption_ready'; caption: string }
  | { type: 'error'; message: string }
  | { type: 'pref_changed'; label: string; enabled: boolean };

export function buildScreenReaderAnnouncement(event: AnnouncementEvent): string {
  switch (event.type) {
    case 'image_selected':
      return `Đã chọn ảnh ${event.name}. Nhấn nút Sinh mô tả ảnh hoặc tổ hợp Alt cộng G để bắt đầu phân tích.`;
    case 'generating':
      return 'Đang phân tích hình ảnh và sinh mô tả tiếng Việt, vui lòng đợi.';
    case 'caption_ready':
      return `Đã sinh xong mô tả ảnh: ${event.caption}`;
    case 'error':
      return `Có lỗi xảy ra: ${event.message}`;
    case 'pref_changed':
      return `${event.label}: ${event.enabled ? 'đã bật' : 'đã tắt'}.`;
  }
}
