import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_ACCESSIBILITY_PREFS,
  buildScreenReaderAnnouncement,
  countActiveAccessibilityModes,
  parseAccessibilityPrefs,
  resolveShortcutAction,
} from './accessibilityUtils';

test('parseAccessibilityPrefs safely handles null, malformed JSON, and valid objects', () => {
  assert.deepEqual(parseAccessibilityPrefs(null), DEFAULT_ACCESSIBILITY_PREFS);
  assert.deepEqual(parseAccessibilityPrefs('{bad json'), DEFAULT_ACCESSIBILITY_PREFS);
  assert.deepEqual(parseAccessibilityPrefs('[]'), DEFAULT_ACCESSIBILITY_PREFS);

  const parsed = parseAccessibilityPrefs(
    JSON.stringify({ autoRead: true, highContrast: 1, largeText: false })
  );
  assert.deepEqual(parsed, {
    autoRead: true,
    highContrast: true,
    largeText: false,
  });
  assert.equal(countActiveAccessibilityModes(parsed), 2);
});

test('resolveShortcutAction maps Alt shortcuts and Escape without hijacking text inputs', () => {
  assert.equal(
    resolveShortcutAction({ key: 'u', altKey: true, ctrlKey: false, metaKey: false }),
    'upload'
  );
  assert.equal(
    resolveShortcutAction({ key: 'G', altKey: true, ctrlKey: false, metaKey: false }),
    'generate'
  );
  assert.equal(
    resolveShortcutAction({ key: 'r', altKey: true, ctrlKey: false, metaKey: false }),
    'toggle_speech'
  );
  assert.equal(
    resolveShortcutAction({ key: 'a', altKey: true, ctrlKey: false, metaKey: false }),
    'toggle_a11y'
  );
  assert.equal(
    resolveShortcutAction({ key: 'Escape', altKey: false, ctrlKey: false, metaKey: false }),
    'stop_speech'
  );

  // Ignore regular typing or Ctrl/Cmd combos
  assert.equal(
    resolveShortcutAction({ key: 'g', altKey: false, ctrlKey: true, metaKey: false }),
    null
  );
  assert.equal(
    resolveShortcutAction({
      key: 'g',
      altKey: true,
      ctrlKey: false,
      metaKey: false,
      targetTagName: 'INPUT',
    }),
    null
  );
  // Alt+A still toggles accessibility panel even from an input
  assert.equal(
    resolveShortcutAction({
      key: 'a',
      altKey: true,
      ctrlKey: false,
      metaKey: false,
      targetTagName: 'INPUT',
    }),
    'toggle_a11y'
  );
});

test('buildScreenReaderAnnouncement produces clear Vietnamese status strings', () => {
  const selected = buildScreenReaderAnnouncement({ type: 'image_selected', name: 'hoi_an.jpg' });
  assert.ok(selected.includes('hoi_an.jpg'));
  assert.ok(selected.includes('Alt cộng G'));

  const ready = buildScreenReaderAnnouncement({
    type: 'caption_ready',
    caption: 'Một con phố cổ rực rỡ đèn lồng.',
  });
  assert.ok(ready.includes('Một con phố cổ rực rỡ đèn lồng.'));

  const pref = buildScreenReaderAnnouncement({
    type: 'pref_changed',
    label: 'Tự động đọc mô tả',
    enabled: true,
  });
  assert.equal(pref, 'Tự động đọc mô tả: đã bật.');
});
