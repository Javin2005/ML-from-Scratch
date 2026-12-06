Javin:
So I have just finished reading the papers and whatching the videos as prep for coding the first part of the project. While it is alot the actual math and reasoning behind how it works is quite straight forward.
The paper *Learning representations by back-propagating errors.* was mainly about how you can teach a network by using backpropagation. Backprop is how you calculate the blame(gradient) for each of the weights then you use gradient descent to nudge each weight a small value(*learning rate*) in the direction against its gradient. By doing this you avoid calculating evry possible path since by using backprop you calculate the blam once per layer and then use it for the layer before. This is how backprop makes the learning of a network more effiecent. The papers main claim is that this teaches the hidden layers useful features on their own since all we do is calculate values from the output of the network.  The video by 3brown1blue demonstrates this by using graphs and animations.
- Also the way you calculate the first step of backpropogation evaluating the cost function which is (output - expected output)^2 then summing up the value for each output and averaging it over all the training examples. We will use cross entropy instead.

*What we will do*
First we define a grid 28*28 that represents the image. This gives us 784 pixels with a value between 0-255 by dividing each pixels value with 255 we get a value between 0 and 1 which represents the grayscale value of that pixel. We make each pixel a node in the networks first layer, 784 nodes. Each of this nodes have a edge that connects to each of the nodes in the next layer(hidden layer). The first hidden layer has 128 nodes. As said before each of this nodes has one edge from the each node in the layer before it. Each of these edges has a weight. The value/activation of the neuron is caluculated by adding up all the the edges weights times the preceding neurons value and then adding a bias that the current neuron has lastly you put this sum into a ReLu that evaluates max(0, x). The old way which is used in the paper uses is a sigmoid function which would then give the neurons a value between 0 and 1. The RelU gives the neurons a value between 0 and infinity.  The nodes in the hidden layer with ReLUe will have a value between 0 and infinity calculated by all the edges weight and also a biase which is how hard are they to activate, a negative baise makes the node harder to activate( the value is lower). They will then have output edges that go to the final layer that only has 10 nodes. This layer uses softmax function to give the probability of each value the node that is most lighten up (has the highest probabilty) will be the networks guess. The values for the images are given by MNIST. The hidden layers  weights are initalised as random small values (or else the network might not be able to learn anything if they start the same) and the learning rate of the network is set as a small value and usually tested until we get a good start.  

*Forward table*

|Step|What|Shape|
|----|----|-----|
|Input|x = the image's 784 pixels, as numbers between 0-1| 784|
|Layer 1| z1 = W1 * x + b1| W1: 128*784, b1: 128-> z1=128|
|Activation| a1 = ReLU(z1)| 128|
|Layer 2| z2 = W2 * a1 + b2| W2: 10 * 128, b2: 10-> z2:10|
|Softmax| p = softmax(z2)| 10|
|Loss| L = -ln(p[correct digit])| one number|

- Softmax: Take the values in the neurons turn the postive by applying f(x) = e^x then divide by the sum of all the values to each new value . This then becomes a probability distribution.
- Loss: Cross-entropy: L = -ln(p[correct digit])
- Why nonlinearty: If we did not pass the equation z = W*x + b through a non lenear function, we would have a linear function in a row whiwh is the same as one linear function. In other words it would be the same as having one layer. 

*Backward table*

|Step|Math|Shape|Which rule|
|----|----|-----|-----------|
|Output blame| $\delta_2$ = p - y| 10| softmax + cross-entropy|
|W2 gradient| dW2 = $\delta_2$*a1^T| 10*128| rule 1: blame * input it saw|
|b2 gradient| db2 = $\delta_2$| 10| bias saw a constant 1|
|blame to hidden| da1 = W2^T *$\delta_2$| 128| rule 2: pass blame back|
|Through ReLU| $\delta_1$ = da1 $\odot$ ReLU'(z1)| 128| slope; 1 when z1 > 0 else 0|
|W1 gradient| dW1 = $\delta_1$ * x^T| 128*784| rule 1|
|b1 graident| db1 = $\delta_1$| 128| bias saw 1|

- The we update the Weights with Weight <- Weight - learning rate * dW for both layers.
- The bias is updated with bias <- bias - learning rate * db

*How to train*
We will train using mini batches. Since MINST gives multiple thousands of images if you changed the weights and biases each time you saw a image a bad image might oush the values the wrong direction.If you instead do all the images immediatly and then update the weights and biases it will be to slow since each pass will only nudge the values once will it is super exakt and you will have to do a lot of passes which makes it to slow. The perfekt middle ground is mini batches. Where we choose a certain amount of images and update the weights  and biases on this amount of images. Which gives us a more exakt nudge just looking at one image whilst also speeding up the training. 

*mini batches forward*
|Step|Math|Shape|
|----|----|----|
|Input|X = B images as a columns| 784*B|
|Layer 1|Z1 = W1 * X + b1| 128*B|
|Activation|A1 = ReLU(Z1)|128*B|
|Layer 2|Z2=W2 * A1 + b2| 10*B|
|Softmax| P = softmax of each column| 10*B|
|Loss| the average of -ln(p[correct]) over the B images| 1|

*mini batches backward*
|Step|Math|Shape|Which rule|
|----|----|-----|-----------|
|Output blame| $\delta_2$ = (P - Y)/B| 10*B| Y = one-hot answers as comuns;/B because the loss is average over the B images|
|W2 gradient| dW2 = $\delta_2$*a1^T| 10*128| rule 1: blame * input it saw|
|b2 gradient| db2 = sum $/delta_2$ over the B columns| 10| the one explicit sum|
|blame to hidden| da1 = W2^T *$\delta_2$| 128*B| rule 2: pass blame back|
|Through ReLU| $\delta_1$ = da1 $\odot$ ReLU'(z1)| 128 * B| slope; 1 when z1 > 0 else 0|
|W1 gradient| dW1 = $\delta_1$ * x^T| 128*784| It sums over batch auto|
|b1 graident| db1 = sum of $/delta_1$, over the B columns| 128| bias saw 1|

- Since the MNIST data comes as rows of images we will transpose the batch data at the start. 