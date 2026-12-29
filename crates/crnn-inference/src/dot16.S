/* ESP32-S3: signed int8 dot product, both arrays 16-byte aligned.
 * Windowed ABI: a2=weights, a3=input, a4=number of 16-byte blocks.
 */
    .section .iram1.crnn_dot16,"ax"
    .align 4
    .global crnn_dot16
    .type crnn_dot16, @function
crnn_dot16:
    entry a1, 32
    ee.zero.accx
    loopgtz a4, .Ldone
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s8.accx q0, q1
.Ldone:
    movi.n a3, 0
    nop
    ee.srs.accx a2, a3, 0
    retw.n
    .size crnn_dot16, .-crnn_dot16
