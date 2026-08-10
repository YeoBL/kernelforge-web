import curriculumIndex from '../generated/curriculum-index.json';
import { apiFetch } from './api';

export type CurriculumTask = {
  id: string;
  title: string;
  difficulty: string;
  category?: string;
  test_count: number;
  hint_count: number;
};

export type CurriculumRuntime = {
  id: string;
  display_name: string;
  editor_language: string;
  availability: string;
  execution_mode: string;
  status_label: string;
  performance_valid: boolean;
  features: string[];
  limitations: string[];
  disclosure: string;
  cloud_available?: boolean;
  cloud_status_label?: string;
};

type DetailMap = Record<string, unknown>;
const CURRICULUM_VERSION = curriculumIndex.content_version;

export const PYTORCH_TASKS = curriculumIndex.pytorch as CurriculumTask[];
export const GPU_TASKS = curriculumIndex.gpu as CurriculumTask[];
export const GPU_RUNTIMES = curriculumIndex.runtimes as CurriculumRuntime[];

let pytorchDetailsPromise: Promise<DetailMap> | null = null;
const gpuDetailsPromises = new Map<string, Promise<DetailMap>>();

async function readStaticMap(path: string): Promise<DetailMap> {
  const separator = path.includes('?') ? '&' : '?';
  const response = await fetch(`${path}${separator}v=${encodeURIComponent(CURRICULUM_VERSION)}`, { cache: 'force-cache' });
  if (!response.ok) throw new Error(`Static curriculum returned ${response.status}`);
  return response.json();
}

export async function loadPytorchTask<T>(taskId: string): Promise<T> {
  pytorchDetailsPromise ??= readStaticMap('/curriculum/pytorch-details.json');
  try {
    const details = await pytorchDetailsPromise;
    if (details[taskId]) return details[taskId] as T;
  } catch {
    pytorchDetailsPromise = null;
  }
  const response = await apiFetch(`/tasks/${encodeURIComponent(taskId)}`);
  if (!response.ok) throw new Error(`PyTorch task returned ${response.status}`);
  return response.json();
}

export async function loadGpuTask<T>(taskId: string, runtimeId: string): Promise<T> {
  let detailsPromise = gpuDetailsPromises.get(runtimeId);
  if (!detailsPromise) {
    detailsPromise = readStaticMap(`/curriculum/gpu-${encodeURIComponent(runtimeId)}.json`);
    gpuDetailsPromises.set(runtimeId, detailsPromise);
  }
  try {
    const details = await detailsPromise;
    if (details[taskId]) return details[taskId] as T;
  } catch {
    gpuDetailsPromises.delete(runtimeId);
  }
  const response = await apiFetch(`/gpu/tasks/${encodeURIComponent(taskId)}?runtime_id=${encodeURIComponent(runtimeId)}`);
  if (!response.ok) throw new Error(`GPU task returned ${response.status}`);
  return response.json();
}

export function preloadPytorchTask(taskId: string): void {
  void loadPytorchTask(taskId).catch(() => undefined);
}

export function preloadGpuTask(taskId: string, runtimeId: string): void {
  void loadGpuTask(taskId, runtimeId).catch(() => undefined);
}
