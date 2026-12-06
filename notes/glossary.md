# Glossary

## MLP

### Network parts
- **Neuron / node:** a unit that multiplies each input by a weight, adds them up, adds a bias, and applies an activation function. Outputs one number.
- **Weight (W):** a knob on the connection between two neurons. Says how much one input matters. Can be any number, positive or negative.
- **Bias (b):** an extra knob per neuron that shifts its sum up or down. Negative makes it harder to activate, positive easier.
- **Parameters (θ):** all weights and biases together. These are what training changes.
- **Layer:** a group of neurons that all take the same inputs.
- **Input layer:** the raw data. For MNIST: 784 pixel values between 0 and 1.
- **Hidden layer:** a layer between input and output. Learns its own features.
- **Output layer:** the last layer. For MNIST: 10 neurons, one per digit.
- **MLP (multilayer perceptron):** a network of fully connected layers: every neuron is connected to every neuron in the previous layer.

### Forward pass
- **Forward pass:** pushing an input through the network, layer by layer, to get a prediction.
- **z (pre-activation):** a neuron's weighted sum plus bias, before the activation. z = Wx + b.
- **a (activation):** a neuron's output after the activation function. a = f(z).
- **Activation function / nonlinearity:** a function applied after the weighted sum. Without it, stacked layers collapse into one linear layer.
- **ReLU:** max(0, z). Negative becomes 0, positive stays. Output range 0 to infinity. Slope: 1 if z > 0, else 0.
- **Sigmoid (σ):** 1 / (1 + e^(-z)). Squashes to between 0 and 1. Used in the 1986 paper. Flat at both ends, so gradients become tiny there.
- **Scores / logits:** the raw output numbers (z of the last layer) before softmax.
- **Softmax:** turns scores into probabilities: apply e^x to each, then divide by the sum. Outputs are between 0 and 1 and add up to 1.
- **p (predicted probabilities):** the softmax output. The network's guess is the digit with the highest p.
- **One-hot (y):** the correct answer as a vector: 1 at the correct digit, 0 everywhere else.

### Loss
- **Loss / cost (L or E):** one number measuring how wrong the prediction is. Lower is better.
- **Squared error:** sum of (output - target)^2. The loss used in the 1986 paper.
- **Cross-entropy:** -ln(p[correct digit]). The loss we use. Punishes confident wrong answers hard.
- **ln(10) ≈ 2.30:** expected cross-entropy for 10 classes before training (random guessing gives about 0.1 per digit).

### Backward pass
- **Derivative / gradient:** how much the loss changes when you nudge a value a tiny bit. The gradient is the derivative for every parameter at once.
- **Chain rule:** to get how A affects C through B, multiply (how A affects B) by (how B affects C).
- **Backpropagation (backprop):** computing all gradients by starting at the loss and walking backwards, reusing each layer's result for the layer before.
- **δ (delta, "blame"):** the gradient of the loss with respect to a layer's z. Passed backwards from layer to layer.
- **Rule 1:** weight gradient = blame × the input the weight saw. dW = δ a^T.
- **Rule 2:** blame for the previous layer = weights transposed × blame. W^T δ.
- **p - y:** the output blame when softmax and cross-entropy are combined.
- **⊙ (elementwise product):** multiply two same-shaped arrays entry by entry.
- **Outer product:** column × row = a matrix. Used in dW = δ a^T.
- **Transpose (^T):** flip a matrix over its diagonal, rows become columns. Reverses the direction of the arrows in backprop.

### Training
- **Gradient descent:** update every parameter a small step against its gradient: W ← W - η · dW.
- **Learning rate (η, eta):** the step size. Too big overshoots, too small crawls. Chosen by hand (a hyperparameter).
- **Hyperparameter:** a setting you choose, not learned by the network (learning rate, batch size, hidden size).
- **Mini-batch:** a small group of B examples (e.g. 64) whose gradients are averaged for one update.
- **Batch size (B):** the number of examples in a mini-batch.
- **SGD (stochastic gradient descent):** gradient descent using mini-batches. "Stochastic" because each batch is a random sample.
- **Epoch:** one full pass through all training examples.
- **Momentum:** each update also keeps a fraction of the previous update, like a ball rolling downhill. In the 1986 paper.
- **Learning rate schedule:** making the learning rate smaller over time.
- **Adam:** an optimizer that adapts the step size separately for each parameter.

### Initialization
- **Initialization:** the starting values of the parameters.
- **Symmetry breaking:** weights must start random, or all neurons in a layer stay identical forever.
- **He / Glorot initialization:** random weights scaled by about 1/sqrt(number of inputs), so signals keep roughly the same size through the layers.
- **Dead neuron:** a ReLU neuron whose z is always negative. Its output and gradient are 0, so it never learns.

### Data and evaluation
- **MNIST:** 70,000 images of handwritten digits, 28×28 grayscale. 60,000 train, 10,000 test.
- **Normalization:** dividing pixel values (0-255) by 255 to get 0-1.
- **Training set:** examples the network learns from.
- **Validation set:** examples held out from training, used to choose hyperparameters.
- **Test set:** examples used once at the end to report the final result.
- **Accuracy:** fraction of examples where the guess equals the correct digit.

### Sanity checks
- **Finite differences:** estimating a gradient by nudging one parameter and measuring the change in loss. Slow but simple.
- **Gradient check:** comparing your backprop gradients to finite differences to catch bugs.
- **Overfitting a tiny batch:** training on 10-20 examples until loss is about 0. If it can't, there's a bug.
- **Credit assignment problem:** how to decide how much each hidden neuron is to blame for an error. Backprop solves it.