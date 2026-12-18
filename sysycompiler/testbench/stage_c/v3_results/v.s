	.arch armv8-a
	.text
	.extern getint
	.extern getch
	.extern getfloat
	.extern getarray
	.extern getfarray
	.extern putint
	.extern putch
	.extern putfloat
	.extern putarray
	.extern putfarray
	.extern _sysy_starttime
	.extern _sysy_stoptime

	.global main
	.type main, %function
	.p2align 3
main:
	stp fp, x30, [sp, #-16]
	mov fp, sp
	sub sp, sp, #128
	movz w0, #0
	adrp x1, tensor_0
	add x1, x1, :lo12:tensor_0
	str x19, [fp, #-24]
	add x1, x1, w0, SXTW
	mov x0, x1
	bl getfarray
	adrp x1, tensor_1
	movz w0, #0
	add x1, x1, :lo12:tensor_1
	add x1, x1, w0, SXTW
	mov x0, x1
	bl getfarray
	adrp x1, tensor_2
	movz w0, #0
	add x1, x1, :lo12:tensor_2
	add x1, x1, w0, SXTW
	mov x0, x1
	bl getfarray
	str wzr, [sp, #24]
	b bb_1
bb_1:
	ldr w7, [sp, #24]
	cmp w7, #3
	b.lt bb_2
	b bb_3
bb_2:
	lsl w0, w7, #2
	lsl w1, w7, #3
	add w0, w0, w7
	sub w10, w1, w7
	mov w9, w0
	add w11, w0, #5
	b bb_19
bb_19:
	lsl w0, w9, #2
	adrp x1, tensor_0
	str wzr, [sp, #20]
	add x1, x1, :lo12:tensor_0
	add x15, x1, w0, SXTW
	b bb_4
bb_4:
	ldr w16, [sp, #20]
	cmp w16, #4
	b.lt bb_5
	b bb_6
bb_5:
	add w0, w10, w16
	mov w2, w16
	stp x7, x9, [fp, #-40]
	lsl w0, w0, #2
	adrp x1, tensor_3
	add x1, x1, :lo12:tensor_3
	lsl w2, w2, #2
	add x19, x1, w0, SXTW
	adrp x0, tensor_1
	stp x10, x11, [fp, #-56]
	add x0, x0, :lo12:tensor_1
	lsl w1, w16, #2
	add x14, x0, w2, SXTW
	adrp x0, tensor_2
	add x0, x0, :lo12:tensor_2
	movz w17, #5
	stp x15, x16, [fp, #-72]
	add x13, x0, w1, SXTW
	movz w12, #7
	mov x0, x19
	mov x1, x15
	mov x2, x14
	mov w3, w17
	mov w4, w12
	mov w5, wzr
	mov x6, x13
	bl .Lsysy_vec_0
	ldp x15, x16, [fp, #-72]
	ldp x10, x11, [fp, #-56]
	add w0, w16, #4
	ldp x7, x9, [fp, #-40]
	str w0, [sp, #20]
	b bb_4
bb_6:
	movz w0, #4
	str w0, [sp, #16]
	b bb_7
bb_7:
	ldr w6, [sp, #16]
	cmp w6, #7
	b.lt bb_8
	b bb_9
bb_8:
	add w5, w10, w6
	mov w0, w6
	b bb_18
bb_18:
	movz w1, #0
	fmov s0, w1
	str s0, [sp, #12]
	str w9, [sp, #4]
	str w0, [sp, #8]
	b bb_10
bb_10:
	ldr w4, [sp, #8]
	ldr w2, [sp, #4]
	ldr s2, [sp, #12]
	cmp w2, w11
	b.lt bb_11
	b bb_12
bb_11:
	lsl w0, w2, #2
	adrp x1, tensor_0
	add x1, x1, :lo12:tensor_0
	lsl w3, w4, #2
	add x0, x1, w0, SXTW
	adrp x1, tensor_1
	ldr s1, [x0]
	add x1, x1, :lo12:tensor_1
	add w2, w2, #1
	add x1, x1, w3, SXTW
	add w0, w4, #7
	ldr s0, [x1]
	fmul s0, s1, s0
	fadd s0, s2, s0
	str s0, [sp, #12]
	str w2, [sp, #4]
	str w0, [sp, #8]
	b bb_10
bb_12:
	lsl w0, w6, #2
	adrp x1, tensor_2
	add x1, x1, :lo12:tensor_2
	add x0, x1, w0, SXTW
	ldr s0, [x0]
	fadd s0, s2, s0
	fcmp s0, 0.0
	str s0, [sp]
	b.lt bb_13
	b bb_14
bb_13:
	movz w0, #0
	fmov s0, w0
	str s0, [sp]
	b bb_14
bb_14:
	ldr s0, [sp]
	lsl w0, w5, #2
	adrp x2, tensor_3
	add x2, x2, :lo12:tensor_3
	add w1, w6, #1
	add x0, x2, w0, SXTW
	str s0, [x0]
	str w1, [sp, #16]
	b bb_7
bb_9:
	add w0, w7, #1
	str w0, [sp, #24]
	b bb_1
bb_3:
	movz w0, #0
	adrp x1, tensor_3
	add x1, x1, :lo12:tensor_3
	movz w3, #21
	add x2, x1, w0, SXTW
	mov w0, w3
	mov x1, x2
	bl putfarray
	movz w0, #0
	ldr x19, [fp, #-24]
	mov sp, fp
	ldp fp, x30, [sp, #-16]
	ret


	.section .bss
	.p2align 3
	.global tensor_0
	.type tensor_0, %object
tensor_0:
	.zero 60

	.section .bss
	.p2align 3
	.global tensor_1
	.type tensor_1, %object
tensor_1:
	.zero 140

	.section .bss
	.p2align 3
	.global tensor_2
	.type tensor_2, %object
tensor_2:
	.zero 28

	.section .bss
	.p2align 3
	.global tensor_3
	.type tensor_3, %object
tensor_3:
	.zero 84


	.text
	.p2align 4
	.type .Lsysy_vec_0, %function
.Lsysy_vec_0:
	movi v0.4s, #0
	cbz w5, .Lsysy_vec_0_k
	ldr q0, [x0]
.Lsysy_vec_0_k:
	ld1r {v1.4s}, [x1], #4
	ldr q2, [x2]
	add x2, x2, w4, uxtw #2
	fmul v3.4s, v1.4s, v2.4s
	fadd v0.4s, v0.4s, v3.4s
	subs w3, w3, #1
	b.ne .Lsysy_vec_0_k
	ldr q1, [x6]
	fadd v2.4s, v0.4s, v1.4s
	movi v3.4s, #0
	fmax v0.4s, v2.4s, v3.4s
	str q0, [x0]
	ret
	.size .Lsysy_vec_0, .-.Lsysy_vec_0
