import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCameraConstraints,
  createCapturedPhotoFilename,
  mapCameraErrorMessage,
  shouldRetryWithBasicVideoConstraints,
} from './cameraUtils';

test('buildCameraConstraints builds audio-free video constraints with ideal facingMode', () => {
  const rear = buildCameraConstraints('environment');
  assert.equal(rear.audio, false);
  assert.deepEqual(rear.video, {
    facingMode: { ideal: 'environment' },
    width: { ideal: 1280 },
    height: { ideal: 720 },
  });

  const front = buildCameraConstraints('user');
  assert.equal((front.video as MediaTrackConstraints).facingMode && true, true);
  assert.deepEqual((front.video as MediaTrackConstraints).facingMode, { ideal: 'user' });
});

test('mapCameraErrorMessage returns clear Vietnamese guidance for camera permission and device errors', () => {
  assert.match(mapCameraErrorMessage({ name: 'NotAllowedError' }, true), /chặn quyền truy cập camera/i);
  assert.match(mapCameraErrorMessage({ name: 'NotFoundError' }, true), /Không tìm thấy camera/i);
  assert.match(mapCameraErrorMessage({ name: 'NotReadableError' }, true), /ứng dụng khác sử dụng/i);
  assert.match(mapCameraErrorMessage({ name: 'UnknownError' }, false), /HTTPS/i);
});

test('shouldRetryWithBasicVideoConstraints flags constraint mismatches only', () => {
  assert.equal(shouldRetryWithBasicVideoConstraints({ name: 'OverconstrainedError' }), true);
  assert.equal(shouldRetryWithBasicVideoConstraints({ name: 'NotAllowedError' }), false);
  assert.equal(shouldRetryWithBasicVideoConstraints(null), false);
});

test('createCapturedPhotoFilename formats deterministic timestamped JPEG filenames', () => {
  const sampleDate = new Date(2026, 10, 28, 9, 5, 7);
  assert.equal(createCapturedPhotoFilename(sampleDate), 'chup-anh-20261128-090507.jpg');
});
