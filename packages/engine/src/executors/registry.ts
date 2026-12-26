import type { ExecutorKind } from '@tabgrid/protocol';
import { BuiltinDemoExecutor } from './builtin_demo.js';
import { JsModuleExecutor } from './js_module.js';
import type { TaskExecutor } from './types.js';
import { WasmKernelExecutor } from './wasm_kernel.js';
import { WebGpuComputeExecutor } from './webgpu_compute.js';

/**
 * Registry mapping ExecutorKind identifiers to concrete TaskExecutor instances.
 */
export class ExecutorRegistry {
  private readonly executors = new Map<ExecutorKind, TaskExecutor>();

  register(executor: TaskExecutor): this {
    this.executors.set(executor.kind, executor);
    return this;
  }

  get(kind: ExecutorKind): TaskExecutor | undefined {
    return this.executors.get(kind);
  }

  has(kind: ExecutorKind): boolean {
    return this.executors.has(kind);
  }

  listKinds(): ExecutorKind[] {
    return Array.from(this.executors.keys());
  }
}

export interface DefaultRegistryOptions {
  baseUrl?: string;
  sameOriginOnly?: boolean;
  allowedOrigins?: string[];
}

/**
 * Creates a registry pre-populated with all built-in TabGrid executors.
 */
export function createDefaultRegistry(
  options: DefaultRegistryOptions = {},
): ExecutorRegistry {
  return new ExecutorRegistry()
    .register(
      new JsModuleExecutor({
        baseUrl: options.baseUrl,
        sameOriginOnly: options.sameOriginOnly,
        allowedOrigins: options.allowedOrigins,
      }),
    )
    .register(new WasmKernelExecutor())
    .register(new WebGpuComputeExecutor())
    .register(new BuiltinDemoExecutor());
}
