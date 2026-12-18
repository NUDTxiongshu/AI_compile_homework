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
	sub sp, sp, #192
	movz w0, #0
	adrp x1, tensor_0
	add x1, x1, :lo12:tensor_0
	str x21, [fp, #-40]
	add x1, x1, w0, SXTW
	mov x0, x1
	stp x19, x20, [fp, #-32]
	bl getfarray
	movz w1, #0
	adrp x0, tensor_1
	add x0, x0, :lo12:tensor_1
	add x1, x0, w1, SXTW
	mov x0, x1
	bl getfarray
	str wzr, [sp, #32]
	b bb_1
bb_1:
	ldr w6, [sp, #32]
	cmp w6, #128
	b.lt bb_2
	b bb_3
bb_2:
	add w0, w6, #32
	movz w1, #128
	cmp w0, #128
	str w1, [sp, #28]
	b.lt bb_4
	b bb_5
bb_4:
	str w0, [sp, #28]
	b bb_5
bb_5:
	ldr w7, [sp, #28]
	b bb_31
bb_31:
	str wzr, [sp, #24]
	b bb_6
bb_6:
	ldr w9, [sp, #24]
	cmp w9, #128
	b.lt bb_7
	b bb_8
bb_7:
	add w0, w9, #32
	movz w1, #128
	cmp w0, #128
	str w1, [sp, #20]
	b.lt bb_9
	b bb_10
bb_9:
	str w0, [sp, #20]
	b bb_10
bb_10:
	ldr w0, [sp, #20]
	movz w1, #128
	cmp w0, #128
	str w1, [sp, #16]
	b.lt bb_11
	b bb_12
bb_11:
	str w0, [sp, #16]
	b bb_12
bb_12:
	ldr w10, [sp, #16]
	b bb_30
bb_30:
	str wzr, [sp, #12]
	b bb_13
bb_13:
	ldr w11, [sp, #12]
	cmp w11, #128
	b.lt bb_14
	b bb_15
bb_14:
	add w0, w11, #64
	movz w1, #128
	cmp w0, #128
	str w1, [sp, #8]
	b.lt bb_16
	b bb_17
bb_16:
	str w0, [sp, #8]
	b bb_17
bb_17:
	ldr w0, [sp, #8]
	lsl w13, w11, #7
	b bb_29
bb_29:
	sub w14, w0, w11
	str w6, [sp, #4]
	b bb_18
bb_18:
	ldr w15, [sp, #4]
	cmp w15, w7
	b.lt bb_19
	b bb_20
bb_19:
	lsl w0, w15, #7
	lsl w12, w15, #7
	add w0, w0, w11
	b bb_28
bb_28:
	lsl w0, w0, #2
	adrp x1, tensor_0
	str w9, [sp]
	add x1, x1, :lo12:tensor_0
	add x17, x1, w0, SXTW
	b bb_21
bb_21:
	ldr w19, [sp]
	cmp w19, w10
	b.lt bb_22
	b bb_23
bb_22:
	add w0, w12, w19
	add w1, w13, w19
	stp x6, x7, [fp, #-56]
	lsl w0, w0, #2
	adrp x2, tensor_2
	add x2, x2, :lo12:tensor_2
	lsl w1, w1, #2
	add x21, x2, w0, SXTW
	adrp x0, tensor_1
	stp x9, x10, [fp, #-72]
	add x0, x0, :lo12:tensor_1
	movz w20, #128
	add x16, x0, w1, SXTW
	mov x0, x21
	stp x11, x12, [fp, #-88]
	mov x1, x17
	mov x2, x16
	mov w3, w14
	mov w4, w20
	mov w5, w11
	stp x13, x14, [fp, #-104]
	stp x15, x17, [fp, #-120]
	bl .Lsysy_vec_0
	add w0, w19, #32
	ldp x15, x17, [fp, #-120]
	ldp x13, x14, [fp, #-104]
	ldp x11, x12, [fp, #-88]
	ldp x9, x10, [fp, #-72]
	ldp x6, x7, [fp, #-56]
	str w0, [sp]
	b bb_21
bb_23:
	add w0, w15, #1
	str w0, [sp, #4]
	b bb_18
bb_20:
	add w0, w11, #64
	str w0, [sp, #12]
	b bb_13
bb_15:
	add w0, w9, #32
	str w0, [sp, #24]
	b bb_6
bb_8:
	add w0, w6, #32
	str w0, [sp, #32]
	b bb_1
bb_3:
	movz w1, #0
	adrp x0, tensor_2
	add x0, x0, :lo12:tensor_2
	movz w3, #16384
	add x2, x0, w1, SXTW
	mov w0, w3
	mov x1, x2
	bl putfarray
	movz w0, #0
	ldp x19, x20, [fp, #-32]
	mov sp, fp
	ldr x21, [fp, #-40]
	ldp fp, x30, [sp, #-16]
	ret


	.section .bss
	.p2align 3
	.global tensor_0
	.type tensor_0, %object
tensor_0:
	.zero 65536

	.section .bss
	.p2align 3
	.global tensor_1
	.type tensor_1, %object
tensor_1:
	.zero 65536

	.section .bss
	.p2align 3
	.global tensor_2
	.type tensor_2, %object
tensor_2:
	.zero 65536


	.text
	.p2align 4
	.type .Lsysy_vec_0, %function
.Lsysy_vec_0:
	cbnz w5, .Lsysy_vec_0_reload
	movi v16.4s, #0
	movi v17.4s, #0
	movi v18.4s, #0
	movi v19.4s, #0
	movi v20.4s, #0
	movi v21.4s, #0
	movi v22.4s, #0
	movi v23.4s, #0
	b .Lsysy_vec_0_k
.Lsysy_vec_0_reload:
	ldr q16, [x0, #0]
	ldr q17, [x0, #16]
	ldr q18, [x0, #32]
	ldr q19, [x0, #48]
	ldr q20, [x0, #64]
	ldr q21, [x0, #80]
	ldr q22, [x0, #96]
	ldr q23, [x0, #112]
.Lsysy_vec_0_k:
	ld1r {v1.4s}, [x1], #4
	ldr q2, [x2, #0]
	fmul v3.4s, v1.4s, v2.4s
	fadd v16.4s, v16.4s, v3.4s
	ldr q2, [x2, #16]
	fmul v3.4s, v1.4s, v2.4s
	fadd v17.4s, v17.4s, v3.4s
	ldr q2, [x2, #32]
	fmul v3.4s, v1.4s, v2.4s
	fadd v18.4s, v18.4s, v3.4s
	ldr q2, [x2, #48]
	fmul v3.4s, v1.4s, v2.4s
	fadd v19.4s, v19.4s, v3.4s
	ldr q2, [x2, #64]
	fmul v3.4s, v1.4s, v2.4s
	fadd v20.4s, v20.4s, v3.4s
	ldr q2, [x2, #80]
	fmul v3.4s, v1.4s, v2.4s
	fadd v21.4s, v21.4s, v3.4s
	ldr q2, [x2, #96]
	fmul v3.4s, v1.4s, v2.4s
	fadd v22.4s, v22.4s, v3.4s
	ldr q2, [x2, #112]
	fmul v3.4s, v1.4s, v2.4s
	fadd v23.4s, v23.4s, v3.4s
	add x2, x2, w4, uxtw #2
	subs w3, w3, #1
	b.ne .Lsysy_vec_0_k
	str q16, [x0, #0]
	str q17, [x0, #16]
	str q18, [x0, #32]
	str q19, [x0, #48]
	str q20, [x0, #64]
	str q21, [x0, #80]
	str q22, [x0, #96]
	str q23, [x0, #112]
	ret
	.size .Lsysy_vec_0, .-.Lsysy_vec_0
