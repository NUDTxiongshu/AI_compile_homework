.text
.global main
main:
    adr x0, input
    ldr q0, [x0]
    fadd v1.4s, v0.4s, v0.4s
    fmul v2.4s, v1.4s, v0.4s
    sub sp, sp, #16
    str q2, [sp]
    ldr q3, [sp]
    add sp, sp, #16
    ldr q4, [x0, #16]
    cmeq v5.4s, v3.4s, v4.4s
    uminv s6, v5.4s
    fmov w0, s6
    add w0, w0, #1
    ret
.balign 16
input:
    .float 1.0, -2.0, 3.0, -4.0
    .float 2.0, 8.0, 18.0, 32.0
