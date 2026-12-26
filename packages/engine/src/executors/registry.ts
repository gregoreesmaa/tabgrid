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

/**
 * Creates a registry pre-populated with all built-in TabGrid executors.
 */
export function createDefaultRegistry(): ExecutorRegistry {
  return new ExecutorRegistry()
    .register(new JsModuleExecutor())
    .register(new WasmKernelExecutor())
    .register(new WebGpuComputeExecutor())
    .register(new BuiltinDemoExecutor());
}
