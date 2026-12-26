;; Reference WebAssembly Text (WAT) source for kernel.wasm.
;; Built with zero external dependencies by ./build_wasm.mjs.
;;
;; Exports:
;;   - add_squares(a: i32, b: i32) -> i32        : returns a*a + b*b
;;   - sum_of_squares(n: i32) -> i32             : returns sum_{i=1..n} i*i (0 if n <= 0)

(module
  (func (export "add_squares") (param $a i32) (param $b i32) (result i32)
    (i32.add
      (i32.mul (local.get $a) (local.get $a))
      (i32.mul (local.get $b) (local.get $b))
    )
  )

  (func (export "sum_of_squares") (param $n i32) (result i32)
    (local $i i32)
    (local $acc i32)
    (block $done
      (loop $loop
        (br_if $done (i32.ge_s (local.get $i) (local.get $n)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (local.set $acc
          (i32.add
            (local.get $acc)
            (i32.mul (local.get $i) (local.get $i))
          )
        )
        (br $loop)
      )
    )
    (local.get $acc)
  )
)
