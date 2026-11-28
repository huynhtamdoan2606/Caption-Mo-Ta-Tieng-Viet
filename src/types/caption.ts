export type CaptionStyle = 'natural' | 'detailed' | 'concise';

export type InferenceEngine = 'cloud' | 'custom';

export type ActiveTab = 'studio' | 'history' | 'api' | 'architecture';

export interface AccessibilityPreferences {
  autoRead: boolean;
  highContrast: boolean;
  largeText: boolean;
}

export interface SelectedImage {
  id: string;
  name: string;
  src: string;
  mimeType: string;
  sizeBytes: number;
  width?: number;
  height?: number;
  isSample?: boolean;
  sampleLocation?: string;
}

export interface CaptionAnalysis {
  subject: string;
  action: string;
  setting: string;
  keywords: string[];
}

export interface CaptionResult {
  caption: string;
  style: CaptionStyle;
  analysis: CaptionAnalysis;
  engineUsed: InferenceEngine;
  modelLabel: string;
  processingMs: number;
  createdAt: string;
}

export interface HistoryItem {
  id: string;
  imageName: string;
  thumbnailSrc: string;
  caption: string;
  style: CaptionStyle;
  analysis: CaptionAnalysis;
  engineUsed: InferenceEngine;
  modelLabel: string;
  processingMs: number;
  createdAt: string;
}

export interface SampleImage {
  id: string;
  title: string;
  location: string;
  src: string;
  fileName: string;
  mimeType: string;
  alt: string;
}

export interface TrainingPoint {
  step: number;
  loss: number;
}

export interface CheckpointArtifact {
  fileName: string;
  type: string;
  sizeLabel: string;
  sha256: string;
  role: string;
}
