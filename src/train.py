import tensorflow as tf
from model import create_model
from physics import heat_equation_loss


@tf.function
def train_step(x,t):

    with tf.GradientTape() as tape:

        T_pred = model(tf.concat([x,t],axis=1))

        loss_data = tf.reduce_mean(tf.square(T_pred-T_data))

        loss_phys = heat_equation_loss(model,x,t,alpha)

        loss = loss_data + loss_phys

    gradients = tape.gradient(loss,model.trainable_variables+[alpha])
    optimizer.apply_gradients(zip(gradients,model.trainable_variables+[alpha]))

    return loss

model = create_model()

alpha = tf.Variable(0.5,trainable=True,dtype=tf.float32)

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

N = 5000

x = tf.random.uniform((N,1),0,1)
t = tf.random.uniform((N,1),0,1)

alpha_true = 0.1

T_data = (tf.sin(tf.constant(3.14159)*x) * tf.exp( -alpha_true * tf.constant(3.14159)**2 * t))

for epoch in range(5000):
    loss = train_step(x,t)

    if epoch % 500 == 0:
        print(epoch,"loss:",float(loss),"alpha:",float(alpha))