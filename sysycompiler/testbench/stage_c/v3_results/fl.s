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
	stp x19, x20, [fp, #-32]
	add x1, x1, w0, SXTW
	mov x0, x1
	bl getfarray
	adrp x1, tensor_1
	movz w0, #0
	add x1, x1, :lo12:tensor_1
	add x1, x1, w0, SXTW
	mov x0, x1
	bl getfarray
	movz w1, #0
	adrp x0, tensor_2
	add x0, x0, :lo12:tensor_2
	add x1, x0, w1, SXTW
	mov x0, x1
	bl getfarray
	str wzr, [sp, #64]
	b bb_1
bb_1:
	ldr w3, [sp, #64]
	cmp w3, #3
	b.lt bb_2
	b bb_3
bb_2:
	lsl w0, w3, #2
	lsl w1, w3, #3
	add w0, w0, w3
	sub w4, w1, w3
	mov w5, w0
	add w6, w0, #5
	b bb_32
bb_32:
	str wzr, [sp, #60]
	b bb_4
bb_4:
	ldr w7, [sp, #60]
	cmp w7, #4
	b.lt bb_5
	b bb_31
bb_5:
	add w11, w4, w7
	mov w12, w7
	add w10, w11, #1
	add w9, w11, #2
	add w2, w11, #3
	b bb_6
bb_6:
	movz w0, #0
	movz w13, #0
	fmov s0, w0
	movz w1, #0
	movz w0, #0
	fmov s2, w13
	str s0, [sp, #40]
	fmov s0, w1
	fmov s1, w0
	str w12, [sp, #44]
	str s2, [sp, #36]
	str s0, [sp, #56]
	str s1, [sp, #52]
	str w5, [sp, #48]
	b bb_7
bb_7:
	ldr w17, [sp, #48]
	ldr s7, [sp, #52]
	cmp w17, w6
	ldr s6, [sp, #56]
	ldr s16, [sp, #36]
	ldr w16, [sp, #44]
	ldr s1, [sp, #40]
	b.lt bb_8
	b bb_9
bb_8:
	add w13, w16, #1
	add w14, w16, #2
	add w19, w16, #3
	lsl w0, w17, #2
	adrp x1, tensor_0
	lsl w12, w16, #2
	add x1, x1, :lo12:tensor_0
	adrp x20, tensor_1
	add x0, x1, w0, SXTW
	add x20, x20, :lo12:tensor_1
	ldr s5, [x0]
	add x1, x20, w12, SXTW
	lsl w0, w13, #2
	add x15, x20, w0, SXTW
	lsl w0, w14, #2
	add x13, x20, w0, SXTW
	lsl w0, w19, #2
	ldr s0, [x1]
	add x12, x20, w0, SXTW
	add w1, w17, #1
	add w0, w16, #7
	ldr s2, [x15]
	fmul s0, s5, s0
	ldr s4, [x13]
	fadd s1, s1, s0
	ldr s3, [x12]
	fmul s0, s5, s2
	str s1, [sp, #40]
	fadd s2, s6, s0
	str w0, [sp, #44]
	fmul s0, s5, s4
	fadd s1, s7, s0
	fmul s0, s5, s3
	fadd s0, s16, s0
	str s0, [sp, #36]
	str s2, [sp, #56]
	str s1, [sp, #52]
	str w1, [sp, #48]
	b bb_7
bb_9:
	add w12, w7, #1
	add w13, w7, #2
	add w14, w7, #3
	lsl w0, w7, #2
	adrp x1, tensor_2
	add x1, x1, :lo12:tensor_2
	add x0, x1, w0, SXTW
	ldr s0, [x0]
	fadd s0, s1, s0
	fcmp s0, 0.0
	str s0, [sp, #32]
	b.lt bb_10
	b bb_11
bb_10:
	movz w0, #0
	fmov s0, w0
	str s0, [sp, #32]
	b bb_11
bb_11:
	ldr s3, [sp, #32]
	lsl w1, w12, #2
	adrp x0, tensor_2
	add x0, x0, :lo12:tensor_2
	add x0, x0, w1, SXTW
	ldr s0, [x0]
	fadd s0, s6, s0
	fcmp s0, 0.0
	str s0, [sp, #28]
	b.lt bb_12
	b bb_13
bb_12:
	movz w0, #0
	fmov s0, w0
	str s0, [sp, #28]
	b bb_13
bb_13:
	ldr s2, [sp, #28]
	lsl w1, w13, #2
	adrp x0, tensor_2
	add x0, x0, :lo12:tensor_2
	add x0, x0, w1, SXTW
	ldr s0, [x0]
	fadd s0, s7, s0
	fcmp s0, 0.0
	str s0, [sp, #24]
	b.lt bb_14
	b bb_15
bb_14:
	movz w0, #0
	fmov s0, w0
	str s0, [sp, #24]
	b bb_15
bb_15:
	ldr s1, [sp, #24]
	lsl w0, w14, #2
	adrp x1, tensor_2
	add x1, x1, :lo12:tensor_2
	add x0, x1, w0, SXTW
	ldr s0, [x0]
	fadd s0, s16, s0
	fcmp s0, 0.0
	str s0, [sp, #20]
	b.lt bb_16
	b bb_17
bb_16:
	movz w0, #0
	fmov s0, w0
	str s0, [sp, #20]
	b bb_17
bb_17:
	ldr s0, [sp, #20]
	lsl w1, w11, #2
	adrp x11, tensor_3
	add x11, x11, :lo12:tensor_3
	lsl w0, w10, #2
	add x1, x11, w1, SXTW
	add x10, x11, w0, SXTW
	str s3, [x1]
	lsl w1, w9, #2
	lsl w0, w2, #2
	add x2, x11, w1, SXTW
	add x1, x11, w0, SXTW
	add w0, w7, #4
	str s2, [x10]
	str s1, [x2]
	str s0, [x1]
	str w0, [sp, #60]
	b bb_4
bb_31:
	movz w0, #4
	str w0, [sp, #16]
	b bb_18
bb_18:
	ldr w11, [sp, #16]
	cmp w11, #7
	b.lt bb_19
	b bb_20
bb_19:
	add w10, w4, w11
	mov w0, w11
	b bb_30
bb_30:
	str w5, [sp, #12]
	movz w1, #0
	fmov s0, w1
	str w0, [sp, #8]
	str s0, [sp, #4]
	b bb_21
bb_21:
	ldr s2, [sp, #4]
	ldr w9, [sp, #8]
	ldr w2, [sp, #12]
	cmp w2, w6
	b.lt bb_22
	b bb_23
bb_22:
	lsl w0, w2, #2
	adrp x1, tensor_0
	add x1, x1, :lo12:tensor_0
	lsl w7, w9, #2
	add x0, x1, w0, SXTW
	adrp x1, tensor_1
	ldr s1, [x0]
	add x1, x1, :lo12:tensor_1
	add w2, w2, #1
	add x1, x1, w7, SXTW
	add w0, w9, #7
	ldr s0, [x1]
	fmul s0, s1, s0
	str w2, [sp, #12]
	str w0, [sp, #8]
	fadd s0, s2, s0
	str s0, [sp, #4]
	b bb_21
bb_23:
	lsl w0, w11, #2
	adrp x1, tensor_2
	add x1, x1, :lo12:tensor_2
	add x0, x1, w0, SXTW
	ldr s0, [x0]
	fadd s0, s2, s0
	fcmp s0, 0.0
	str s0, [sp]
	b.lt bb_24
	b bb_25
bb_24:
	movz w0, #0
	fmov s0, w0
	str s0, [sp]
	b bb_25
bb_25:
	ldr s0, [sp]
	lsl w2, w10, #2
	adrp x0, tensor_3
	add x0, x0, :lo12:tensor_3
	add w1, w11, #1
	add x0, x0, w2, SXTW
	str s0, [x0]
	str w1, [sp, #16]
	b bb_18
bb_20:
	add w0, w3, #1
	str w0, [sp, #64]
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
	ldp x19, x20, [fp, #-32]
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
