import tensorflow as tf


def heat_equation_loss(model, x, t, alpha):

    with tf.GradientTape(persistent=True) as tape2:

        tape2.watch([x, t])

        with tf.GradientTape(persistent=True) as tape1:

            tape1.watch([x, t])

            T = model(tf.concat([x, t], axis=1))

        T_x = tape1.gradient(T, x)
        T_t = tape1.gradient(T, t)

    T_xx = tape2.gradient(T_x, x)

    del tape1
    del tape2

    residual = T_t - alpha * T_xx

    return tf.reduce_mean(tf.square(residual))