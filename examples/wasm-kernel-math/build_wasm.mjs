#!/usr/bin/env node
/**
 * Zero-dependency WebAssembly binary builder for examples/wasm-kernel-math.
 * Emits kernel.wasm matching add_squares.wat and verifies it in Node.js.
 */

import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = join(__dirname, 'kernel.wasm');

function uleb128(value) {
  const out = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) {
      byte |= 0x80;
    }
    out.push(byte);
  } while (v !== 0);
  return out;
}

function encodeString(str) {
  const bytes = Array.from(new TextEncoder().encode(str));
  return [...uleb128(bytes.length), ...bytes];
}

function encodeSection(id, payload) {
  return [id, ...uleb128(payload.length), ...payload];
}

function encodeVec(items) {
  return [...uleb128(items.length), ...items.flat()];
}

// Value types
const I32 = 0x7f;
const FUNC_TYPE = 0x60;
const BLOCK_EMPTY = 0x40;

// Opcodes
const OP_BLOCK = 0x02;
const OP_LOOP = 0x03;
const OP_END = 0x0b;
const OP_BR = 0x0c;
const OP_BR_IF = 0x0d;
const OP_LOCAL_GET = 0x20;
const OP_LOCAL_SET = 0x21;
const OP_LOCAL_TEE = 0x22;
const OP_I32_CONST = 0x41;
const OP_I32_GE_S = 0x4e;
const OP_I32_ADD = 0x6a;
const OP_I32_MUL = 0x6c;

// Section 1: Type section
//   type 0: (i32, i32) -> i32
//   type 1: (i32) -> i32
const typeSection = encodeSection(
  1,
  encodeVec([
    [FUNC_TYPE, 2, I32, I32, 1, I32],
    [FUNC_TYPE, 1, I32, 1, I32],
  ]),
);

// Section 3: Function section
//   func 0 -> type 0 (add_squares)
//   func 1 -> type 1 (sum_of_squares)
const funcSection = encodeSection(3, encodeVec([[0], [1]]));

// Section 7: Export section
const exportSection = encodeSection(
  7,
  encodeVec([
    [...encodeString('add_squares'), 0x00, 0],
    [...encodeString('sum_of_squares'), 0x00, 1],
  ]),
);

// Function 0 body: add_squares(a: i32, b: i32) -> i32
const addSquaresBody = [
  0x00, // 0 local declarations
  OP_LOCAL_GET, 0,
  OP_LOCAL_GET, 0,
  OP_I32_MUL,
  OP_LOCAL_GET, 1,
  OP_LOCAL_GET, 1,
  OP_I32_MUL,
  OP_I32_ADD,
  OP_END,
];

// Function 1 body: sum_of_squares(n: i32) -> i32
//   local 0 = n (param)
//   local 1 = i (initialized to 0)
//   local 2 = acc (initialized to 0)
const sumOfSquaresBody = [
  0x01, 0x02, I32, // 1 local decl group: 2 locals of type i32
  OP_BLOCK, BLOCK_EMPTY,
  OP_LOOP, BLOCK_EMPTY,
  OP_LOCAL_GET, 1,
  OP_LOCAL_GET, 0,
  OP_I32_GE_S,
  OP_BR_IF, 1, // break to $done
  OP_LOCAL_GET, 1,
  OP_I32_CONST, 1,
  OP_I32_ADD,
  OP_LOCAL_TEE, 1,
  OP_LOCAL_GET, 1,
  OP_I32_MUL,
  OP_LOCAL_GET, 2,
  OP_I32_ADD,
  OP_LOCAL_SET, 2,
  OP_BR, 0, // continue $loop
  OP_END, // end loop
  OP_END, // end block
  OP_LOCAL_GET, 2,
  OP_END, // end func
];

function encodeBody(body) {
  return [...uleb128(body.length), ...body];
}

// Section 10: Code section
const codeSection = encodeSection(
  10,
  encodeVec([encodeBody(addSquaresBody), encodeBody(sumOfSquaresBody)]),
);

const wasmBytes = Uint8Array.from([
  0x00, 0x61, 0x73, 0x6d, // \0asm magic
  0x01, 0x00, 0x00, 0x00, // version 1
  ...typeSection,
  ...funcSection,
  ...exportSection,
  ...codeSection,
]);

if (!WebAssembly.validate(wasmBytes)) {
  throw new Error('Generated WebAssembly bytes failed WebAssembly.validate()');
}

const { instance } = await WebAssembly.instantiate(wasmBytes);
const { add_squares, sum_of_squares } = instance.exports;

const checks = [
  ['add_squares(3, 4)', add_squares(3, 4), 25],
  ['add_squares(12, 5)', add_squares(12, 5), 169],
  ['sum_of_squares(0)', sum_of_squares(0), 0],
  ['sum_of_squares(-5)', sum_of_squares(-5), 0],
  ['sum_of_squares(10)', sum_of_squares(10), 385],
  ['sum_of_squares(100)', sum_of_squares(100), 338350],
  ['sum_of_squares(1000)', sum_of_squares(1000), 333833500],
];

for (const [label, actual, expected] of checks) {
  if (actual !== expected) {
    throw new Error(`Verification failed for ${label}: expected ${expected}, got ${actual}`);
  }
}

writeFileSync(OUT_PATH, wasmBytes);
const sha256 = createHash('sha256').update(wasmBytes).digest('hex');
console.log(
  JSON.stringify(
    {
      ok: true,
      file: OUT_PATH,
      sizeBytes: wasmBytes.byteLength,
      sha256,
      verified: checks.map(([label, actual]) => ({ call: label, result: actual })),
    },
    null,
    2,
  ),
);
